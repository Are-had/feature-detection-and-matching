import matplotlib.pyplot as plt 
import cv2
import numpy as np 



def show_image(  images, titles=None):
    """images : list of np.ndarray
        List of images to display. Must be a list even for a single image.
        Example: [img] for one image, [img1, img2] for multiple images. => smae things for titles    """


    n_images = len(images)
    n_titles = len(titles)
    if n_images != n_titles :
        print( " the len of images is not the same as len of titels ")
        return
    

    
    if n_images == 1:
        # Une seule image
        img_rgb = cv2.cvtColor(images[0], cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(10, 8))
        plt.imshow(img_rgb)
        plt.title(titles[0])
        plt.axis('off')
        plt.show()
    
    else:
        # Plusieurs images en subplot
        fig, axes = plt.subplots(1, n_images, figsize=(8 * n_images, 8))
        
        
        for idx, (img, title) in enumerate(zip(images, titles)):
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[idx].imshow(img_rgb)
            axes[idx].set_title(title)
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.show()



def rotate_image(image, angle):
    """Rotation d'une image autour de son centre"""
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    
    # Matrice de rotation
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale=1.0)
    
    # Application de la rotation 
    rotated = cv2.warpAffine(
        image, 
        rotation_matrix, 
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )
    
    return rotated, rotation_matrix






def draw_matches(image1, image2, good_matches_kp):
    """
    Dessine les lignes de correspondance entre deux images.
    :param image1: La première image (BGR)
    :param image2: La seconde image (BGR)
    :param good_matches_kp: Liste de paires (kp1, kp2) venant de la fonction match
    :return: Une nouvelle image avec les deux images côte à côte et les lignes
    """
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]

    vis = np.zeros((max(h1, h2), w1 + w2, 3), dtype='uint8')
    vis[:h1, :w1] = image1
    vis[:h2, w1:w1+w2] = image2

    for (kp1, kp2) in good_matches_kp:

        pt1 = (int(kp1[0]), int(kp1[1]))
        pt2 = (int(kp2[0] + w1), int(kp2[1]))
        
        # Dessiner une ligne verte
        cv2.line(vis, pt1, pt2, (0, 255, 0), 1)

    return vis





def compute_homography_dlt(points1, points2):
    assert points1.shape[0] >= 4 and points2.shape[0] >= 4
    assert points1.shape[0] == points2.shape[0]
    A = []
    for p1, p2 in zip(points1, points2):
        x1, y1 = p1
        x2, y2 = p2
        A.append([-x1, -y1, -1, 0, 0, 0, x2 * x1, x2 * y1, x2])
        A.append([0, 0, 0, -x1, -y1, -1, y2 * x1, y2 * y1, y2])

    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def create_panorama(img1, img2, H):
    iH1, iW1 = img1.shape[:2]
    iH2, iW2 = img2.shape[:2]

    points_1 = np.float32([[0, 0], [0, iH1], [iW1, iH1], [iW1, 0]]).reshape(-1, 1, 2)
    points_2 = np.float32([[0, 0], [0, iH2], [iW2, iH2], [iW2, 0]]).reshape(-1, 1, 2)

    points_2_transformed = cv2.perspectiveTransform(points_2, H)
    list_of_points = np.concatenate((points_1, points_2_transformed), axis=0)

    [x_min, y_min] = np.int32(list_of_points.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(list_of_points.max(axis=0).ravel() + 0.5)

    translation_dist = [-x_min, -y_min]
    H_translation = np.array([[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]])

    panorama = cv2.warpPerspective(img2, H_translation.dot(H), (x_max - x_min, y_max - y_min))
    panorama[translation_dist[1]:iH1 + translation_dist[1], translation_dist[0]:iW1 + translation_dist[0]] = img1

    return panorama