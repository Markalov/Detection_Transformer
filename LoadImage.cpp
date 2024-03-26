#include <opencv2/opencv.hpp>
#include <vector>

// Function to divide an image into patches
std::vector<cv::Mat> divideIntoPatches(const cv::Mat &image, int patchSize) {
    std::vector<cv::Mat> patches;
    for (int y = 0; y < image.rows; y += patchSize) {
        for (int x = 0; x < image.cols; x += patchSize) {
            cv::Rect region(x, y, patchSize, patchSize);
            // Check if the region exceeds image boundaries
            if (x + patchSize <= image.cols && y + patchSize <= image.rows) {
                patches.push_back(image(region));
            }
        }
    }
    return patches;
}

int main() {
    // Load an image
    cv::Mat image = cv::imread("E:/DataSet/KITTI_Vision_Benchmark/testing/image_2/000000.png");
    if (image.empty()) {
        std::cerr << "Could not read the image." << std::endl;
        return 1;
    }

    // Specify your patch size (e.g., 16x16 pixels)
    int patchSize = 16;

    // Divide the image into patches
    std::vector<cv::Mat> patches = divideIntoPatches(image, patchSize);

    // Optionally, display the number of patches
    std::cout << "Total patches: " << patches.size() << std::endl;

    // Do something with the patches (e.g., processing, displaying)
    // For example, displaying the first patch
    if (!patches.empty()) {
        cv::imshow("First Patch", patches[0]);
        cv::waitKey(0);
    }

    return 0;
}
