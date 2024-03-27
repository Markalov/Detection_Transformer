#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <map>

// Define a map for object types to colors
std::map<std::string, cv::Scalar> objectColors = {
    {"Car", cv::Scalar(255, 0, 0)},  // Blue
    {"Van", cv::Scalar(0, 255, 0)},  // Green
    {"Truck", cv::Scalar(255, 255, 0)},  // Yellow
    {"Pedestrian", cv::Scalar(255, 0, 0)},  // Red
    {"Person_sitting", cv::Scalar(128, 0, 0)},  // Deep Red
    {"Cyclist", cv::Scalar(219, 112, 147)},  // Pink
    {"Tram", cv::Scalar(173, 255, 47)},  // Green Yellow
    {"Misc", cv::Scalar(0, 0, 0)}  // White
    // Add more object types and colors as needed
};

std::vector<std::tuple<std::string, cv::Rect>> parseLabels(const std::string& labelFilePath) {
    std::vector<std::tuple<std::string, cv::Rect>> labels;
    std::ifstream file(labelFilePath);
    std::string line;
    
    // This loop reads the file line by line. Each line represents a label (object) in the image.
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string objectType;
        double dummy1, dummy2, dummy3;
        double left, top, right, bottom;
        
        // Extracts the object type and bounding box coordinates for each object
        if (iss >> objectType >> dummy1 >> dummy2 >> dummy3 >> left >> top >> right >> bottom) {
            // Skip labels with object type "DontCare"
            if (objectType == "DontCare") {
                continue;
            }
            
            cv::Rect bbox(static_cast<int>(left), static_cast<int>(top),
                          static_cast<int>(right - left), static_cast<int>(bottom - top));
            labels.push_back(std::make_tuple(objectType, bbox));
        }
    }
    
    return labels; // Contains all labels (objects) found in the file
}

void visualizeLabels(cv::Mat& image, const std::vector<std::tuple<std::string, cv::Rect>>& labels) {
    for (const auto& label : labels) {
        const auto& [objectType, bbox] = label;
        cv::Scalar color = objectColors[objectType]; // Assumes you have a map from object types to colors
        
        // Draw bounding box
        cv::rectangle(image, bbox, color, 2);
        
        // Draw label text
        int baseLine;
        cv::Size labelSize = cv::getTextSize(objectType, cv::FONT_HERSHEY_COMPLEX, 0.5, 1, &baseLine);
        cv::rectangle(image, cv::Point(bbox.x, bbox.y - labelSize.height - 10), 
                      cv::Point(bbox.x + labelSize.width, bbox.y), color, cv::FILLED);
        cv::putText(image, objectType, cv::Point(bbox.x, bbox.y - 5), 
                    cv::FONT_HERSHEY_COMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }
}


int main() {
    std::string basePathImage = "E:/DataSet/KITTI_Vision_Benchmark/training/image_2/";
    std::string basePathLabel = "E:/DataSet/KITTI_Vision_Benchmark/label_2/";
    std::string imageExtension = ".png";
    std::string labelExtension = ".txt";
    while (true) {
        std::cout << "Enter image ID (6 digits) or 'exit' to quit: ";
        std::string id;
        std::cin >> id;

        if (id == "exit") {
            break;
        }

        // Construct file paths
        std::string imagePath = basePathImage + id + imageExtension;
        std::string labelPath = basePathLabel + id + labelExtension;

        // Load image
        cv::Mat image = cv::imread(imagePath);
        if (image.empty()) {
            std::cerr << "Could not read the image: " << imagePath << std::endl;
            continue;
        }

        // Parse labels
        auto labels = parseLabels(labelPath);

        // Visualize labels on the image
        visualizeLabels(image, labels);

        // Display the image
        cv::imshow("Labeled Image", image);
        int key = cv::waitKey(0); // Wait for a key press
        if (key == 27) // Escape key
            break;
    }

    
    return 0;
}