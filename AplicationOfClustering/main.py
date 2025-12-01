import cv2
import numpy as np
import random
k = 5

class Main:

    def __init__(self):
        self.image = cv2.imread("Jiggle_stare.png")
        self.shape = self.image.shape
        rows, cols, channels = self.shape
        self.rows, self.cols, self.channels = rows, cols, channels
        new_cols = cols + 250
        self.my_canvas = np.zeros((rows, new_cols, channels), dtype=self.image.dtype)
        #defining self variables in __init__ for convention
        self.centroids = None
        self.quantized_image = None

    def do_k_means(self, max_iters=50):
        data = self.image.reshape((-1, 3))
        data = np.float32(data)

        # random start position in color for attractors
        centroids = np.array([
            [random.randint(0, 255),
             random.randint(0, 255),
             random.randint(0, 255)] for _ in range(k)
        ], dtype=np.float32)

        # defining labels as to avoid call before usage
        labels = np.argmin
        # loops through iterations to find new color means
        for iteration in range(max_iters):
            distances = np.linalg.norm(data[:, None] - centroids[None, :], axis=2)
            labels = np.argmin(distances, axis=1)

            new_centroids = np.zeros_like(centroids)
            #loop through number of attractors
            for i in range(k):
                cluster_pixels = data[labels == i]
                if len(cluster_pixels) > 0:
                    new_centroids[i] = np.mean(cluster_pixels, axis=0)
                else:
                    new_centroids[i] = np.array([random.randint(0, 255) for _ in range(3)], dtype=np.float32)
            # if att overlap with original
            if np.allclose(centroids, new_centroids, atol=1.0):
                print(f"Converged at iteration {iteration}")
                break
            centroids = new_centroids

        quantized = centroids[labels].reshape((self.rows, self.cols, 3))
        quantized = np.uint8(quantized)

        self.centroids = centroids
        self.my_canvas[:, :self.cols] = quantized
        # building color palette
        block_height = self.rows // k
        for i, color in enumerate(centroids.astype(np.uint8)):
            y1 = i * block_height
            y2 = (i + 1) * block_height if i < k - 1 else self.rows
            self.my_canvas[y1:y2, self.cols:] = color  # solid color block

        self.centroids = centroids
        self.quantized_image = quantized

        return self.my_canvas

    def show_result(self):
        """
        Displays the final image
        """
        cv2.imshow("Quantized Image with Color Palette", self.my_canvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    kmeans = Main()
    canvas = kmeans.do_k_means(max_iters=20)
    kmeans.show_result()
    cv2.imwrite("Quantized_with_palette.png", canvas)