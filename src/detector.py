from abc import ABC, abstractmethod
from scipy.ndimage import maximum_filter , convolve 
import numpy as np
import cv2
from scipy.spatial.distance import cdist





class Detector(ABC):

    @abstractmethod
    def Detect_corner(self, image)  : 
        pass



    def compare_keypoints(self, desc1, desc2, metric='correlation', normalize=True):

        
        if metric == 'l1':
            distances = cdist(desc1, desc2, metric='cityblock')
            
        elif metric == 'l2':
            distances = cdist(desc1, desc2, metric='euclidean')
            
        elif metric == 'correlation':
            if normalize:
                # Corrélation croisée normalisée (NCC)
                desc1_centered = desc1 - desc1.mean(axis=1, keepdims=True)
                desc2_centered = desc2 - desc2.mean(axis=1, keepdims=True)
                
                desc1_norm = desc1_centered / (np.linalg.norm(desc1_centered, axis=1, keepdims=True) + 1e-8)
                desc2_norm = desc2_centered / (np.linalg.norm(desc2_centered, axis=1, keepdims=True) + 1e-8)
                
                similarities = desc1_norm @ desc2_norm.T
                
                # Convertir en distance (0 = identique, 2 = opposé)
                distances = 1 - similarities
            else:
                # Corrélation simple (produit scalaire)
                similarities = desc1 @ desc2.T
                distances = -similarities
        
        return distances


    def match(self, desc1, desc2, method='cross_check', metric='correlation', 
            normalize=True, ratio_threshold=0.8, distance_threshold=None):

        
        distances = self.compare_keypoints(desc1, desc2, metric=metric, normalize=normalize)
        matches = []
        
        if method == 'cross_check':
            best_1to2 = np.argmin(distances, axis=1)
            best_2to1 = np.argmin(distances, axis=0)
            
            for i in range(len(desc1)):
                j = best_1to2[i]
                if best_2to1[j] == i:
                    score = distances[i, j]
                    
                    if distance_threshold is None or score < distance_threshold:  # we need to fix distance_threshold 
                        matches.append((i, j, score))
        
        elif method == 'ratio_test':
            for i in range(len(desc1)):
                dists = distances[i, :]
                sorted_idx = np.argsort(dists)
                
                if len(sorted_idx) >= 2:
                    best = sorted_idx[0]
                    second_best = sorted_idx[1]
                    d1 = dists[best]
                    d2 = dists[second_best]
                    
                    if d2 > 0 and (d1 / d2) < ratio_threshold:
                        if distance_threshold is None or d1 < distance_threshold:
                            matches.append((i, best, d1))
        
        return matches


    
    def compute_orientation(self, IMG, keypoints, radius=16, num_bins=36):
       
        image = IMG.copy()
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        # Calcul des gradients
        Ix = np.gradient(gray_image, axis=1)
        Iy = np.gradient(gray_image, axis=0)
        
        # Magnitude et orientation du gradient
        magnitude = np.sqrt(Ix**2 + Iy**2)
        orientation = np.arctan2(Iy, Ix) * 180 / np.pi  
        orientation = (orientation + 360) % 360  
        
        height, width = gray_image.shape
        
        orientations = []
        valid_keypoints = []
        
        for kp in keypoints:
            x, y = int(kp[0]), int(kp[1])
            
            if (x - radius >= 0 and x + radius < width and 
                y - radius >= 0 and y + radius < height):
                
                hist = np.zeros(num_bins)
                
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if dx**2 + dy**2 <= radius**2:
                            px, py = x + dx, y + dy
                            
                            mag = magnitude[py, px]
                            ori = orientation[py, px]
                            
                            bin_idx = int(ori * num_bins / 360) % num_bins
                            hist[bin_idx] += mag
                
                dominant_bin = np.argmax(hist)
                dominant_angle = (dominant_bin * 360 / num_bins)
                
                orientations.append(dominant_angle)
                valid_keypoints.append(kp)
        
        return np.array(orientations), np.array(valid_keypoints)


    def bloc_descriptor(self, IMG, keypoints, radius=8, rotation_invariant=False):
   
        
        image = IMG.copy()
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        height, width = gray_image.shape
        
        # Si rotation invariant, calculer les orientations
        if rotation_invariant:
            orientations, keypoints = self.compute_orientation(IMG, keypoints, radius=radius*2)
        else:
            orientations = np.zeros(len(keypoints))  # angles à 0 (pas de rotation)
        
        descriptors = []
        valid_keypoints = []
        
        for idx, kp in enumerate(keypoints):
            x, y = int(kp[0]), int(kp[1])
            angle = orientations[idx]
            
            if (x - radius >= 0 and x + radius < width and 
                y - radius >= 0 and y + radius < height):
                
                if rotation_invariant:

                    M = cv2.getRotationMatrix2D((x, y), -angle, 1.0)
                    
                    rotated_image = cv2.warpAffine(gray_image, M, (width, height))
                    
                    block = rotated_image[y - radius : y + radius, 
                                        x - radius : x + radius]
                else:
                    # Extraire le bloc normalement (sans rotation)
                    block = gray_image[y - radius : y + radius, 
                                    x - radius : x + radius]
                
                # Vérifier que le bloc a la bonne taille
                if block.shape[0] == 2*radius and block.shape[1] == 2*radius:
                    descriptor = block.flatten()
                    descriptors.append(descriptor)
                    valid_keypoints.append(kp)
        
        if len(descriptors) > 0:
            descriptors = np.array(descriptors, dtype=np.float32)
            valid_keypoints = np.array(valid_keypoints)
        else:
            descriptors = np.array([])
            valid_keypoints = np.array([])
        
        return descriptors, valid_keypoints
        



    def non_maximum_suppression(self,C, nms_window_size):
        
        
        # Trouver le maximum local dans chaque fenêtre
        C_max_local = maximum_filter(C, size=nms_window_size)
        
        local_maxima = (C == C_max_local)

        C_suppressed = np.zeros_like(C)
        C_suppressed[local_maxima] = C[local_maxima]
        
        return C_suppressed
    

    def lbp_descriptor(self, IMG, keypoints, radius=1, n_points=8):
      
        
        image = IMG.copy()
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int32)
        
        height, width = gray_image.shape
        
        descriptors = []
        valid_keypoints = []
        
        # Calculer les angles pour les n_points
        angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        
        for kp in keypoints:
            x, y = int(kp[0]), int(kp[1])
            
            # Vérifier que le keypoint est assez loin des bords
            if (x - radius < 0 or x + radius >= width or 
                y - radius < 0 or y + radius >= height):
                continue
            
            # Intensité du centre
            center_intensity = gray_image[y, x]
            
            # Calculer le code binaire LBP
            binary_array = []
            
            for angle in angles:
                # Coordonnées du voisin sur le cercle
                dy = int(round(y + radius * np.sin(angle)))
                dx = int(round(x + radius * np.cos(angle)))
                
                # Vérifier que le point est dans l'image
                if 0 <= dy < height and 0 <= dx < width:
                    neighbor_intensity = gray_image[dy, dx]
                    binary_array.append(1 if neighbor_intensity >= center_intensity else 0)
                else:
                    binary_array.append(0)
            
            binary_array = self._shift_trailing_zeros_to_start(binary_array)
            
            descriptors.append(binary_array)
            valid_keypoints.append(kp)
        
        # Convertir en arrays numpy
        if len(descriptors) > 0:
            descriptors = np.array(descriptors, dtype=np.float32)
            valid_keypoints = np.array(valid_keypoints)
        else:
            descriptors = np.array([])
            valid_keypoints = np.array([])
        
        return descriptors, valid_keypoints


    def _shift_trailing_zeros_to_start(self, arr):
    
        arr = np.array(arr)
        
        # Compter les zéros à la fin
        trailing_zeros_count = 0
        for i in range(len(arr) - 1, -1, -1):
            if arr[i] == 0:
                trailing_zeros_count += 1
            else:
                break
        
        # Créer le nouveau tableau décalé
        shifted_arr = np.zeros_like(arr)
        shifted_arr[trailing_zeros_count:] = arr[:len(arr) - trailing_zeros_count]
        
        return shifted_arr
            


   

class Harris(Detector) :
    def __init__(self  , K ,   window_type ): 
        super().__init__()
        self.window_type = window_type
        self.k = K
        
    def Detect_corner(self, IMG, window_size, NMS_Activate=False, nms_window=3 , use_percentile_threshold = False): 

        image = IMG.copy()
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. Gradients
        Ix = np.gradient(gray_image, axis=1)
        Iy = np.gradient(gray_image, axis=0)
        
        # 2. Produits
        Ix2 = Ix ** 2
        Iy2 = Iy ** 2
        IxIy = Ix * Iy
        
        # 3. Fenêtre (rectangulaire ou gaussienne)
        if self.window_type == 'rectangular':
            window = np.ones((window_size, window_size))
            
            # Convolution
            a = convolve(Ix2, window)
            c = convolve(Iy2, window)
            b = convolve(IxIy, window)
            
        elif self.window_type == 'Gaussienne':
            # Kernel gaussien 1D avec sigma automatique
            gauss_kernel = cv2.getGaussianKernel(window_size, -1)
            gauss_kernel_2d = gauss_kernel @ gauss_kernel.T  # Produit externe pour 2D
            
            # Convolution avec kernel 2D
            a = convolve(Ix2, gauss_kernel_2d)
            c = convolve(Iy2, gauss_kernel_2d)
            b = convolve(IxIy, gauss_kernel_2d)
        
        # 4. Calcul des valeurs propres
        trace = a + c
        det = a * c - b**2
        delta = np.sqrt(np.maximum(trace**2 - 4*det, 0))  
        
        lambda1 = (trace + delta) / 2
        lambda2 = (trace - delta) / 2
        
        # 5. Score 
        score_C = lambda1 * lambda2 - self.k * (lambda1 + lambda2)**2

        if NMS_Activate:
            score_C = self.non_maximum_suppression(score_C, nms_window)
        
        # 6. Threshold

        if (use_percentile_threshold ) : 
            threshold = np.percentile(score_C, 99) 
        else : 
            threshold = 0.01 * score_C.max()


        corners_yx = np.argwhere(score_C > threshold)          
        corners_xy = corners_yx[:, [1, 0]]  # swap → (x,y)

        # 7. Draw red dots
        image[corners_yx[:, 0], corners_yx[:, 1]] = [0, 0, 255]

        return score_C, corners_xy, image


    
    


  


    

    



class FAST(Detector):
    def __init__(self, threshold=50, n_consecutive=9):

        super().__init__()
        self.threshold = threshold
        self.n_consecutive = n_consecutive
        
        # Cercle de Bresenham (16 points autour du pixel central)
        self.circle_offsets = np.array([
            [0, 3], [1, 3], [2, 2], [3, 1],
            [3, 0], [3, -1], [2, -2], [1, -3],
            [0, -3], [-1, -3], [-2, -2], [-3, -1],
            [-3, 0], [-3, 1], [-2, 2], [-1, 3]
        ])
    
    def Detect_corner(self, IMG, NMS_Activate=False, nms_window=3, use_percentile_threshold=False):
 
        image = IMG.copy()
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        height, width = gray_image.shape
        score_map = np.zeros((height, width), dtype=np.float32)
        
        # Parcourir l'image (en évitant les bordures)
        margin = 3
        for y in range(margin, height - margin):
            for x in range(margin, width - margin):

                center_intensity = gray_image[y, x]
                
                # Vérifier les 16 points du cercle
                circle_values = []
                for dy, dx in self.circle_offsets:
                    pixel_intensity = gray_image[y + dy, x + dx]
                    circle_values.append(pixel_intensity)
                
                circle_values = np.array(circle_values)
                
                # Vérifier si n points consécutifs sont plus clairs ou plus sombres
                brighter = (circle_values >= center_intensity + self.threshold).astype(int)
                darker = (circle_values <= center_intensity - self.threshold).astype(int)
                
                kernel = np.ones(self.n_consecutive)
                
                brighter_extended = np.concatenate([brighter, brighter])  # here we double it so like that we will take care if we have for example 4x1 than 0000..0 5x1 so here we will not detecte it but we we cnocatenate wit will work !!!!
                darker_extended = np.concatenate([darker, darker])
                brighter_conv = np.convolve(brighter_extended, kernel, mode='valid')
                darker_conv = np.convolve(darker_extended, kernel, mode='valid')
                
                # Si n points consécutifs détectés
                if np.any(brighter_conv == self.n_consecutive) or np.any(darker_conv == self.n_consecutive):
                    # Calculer le score comme la somme des différences absolues
                    
                    score = np.sum(np.abs(circle_values - center_intensity))
                    score_map[y, x] = score
        


        if NMS_Activate:
            score_map = self.non_maximum_suppression(score_map, nms_window)
        
        corners_yx = np.argwhere(score_map > 0)
        corners_xy = corners_yx[:, [1, 0]]
        
        image[corners_yx[:, 0], corners_yx[:, 1]] = [0, 0, 255]
        
        return score_map, corners_xy, image






