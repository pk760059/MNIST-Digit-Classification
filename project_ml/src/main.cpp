    #include <iostream>
#include <chrono>
#include "mnist_reader.h"
#include "fc_network.h"
#include "cnn.h"

using namespace std;
using namespace std::chrono;

void runFCNetwork(const vector<vector<double>>& trainImages, 
                 const vector<uint8_t>& trainLabels,
                 const vector<vector<double>>& testImages,
                 const vector<uint8_t>& testLabels) {
    cout << "\n=== Training Fully Connected Network ===\n";
    FCNetwork fc(28*28, 512, 10, 0.001);
    
    auto start = high_resolution_clock::now();
    fc.train(trainImages, trainLabels, 20, 0.01, 0.98, 64);
    auto stop = high_resolution_clock::now();
    
    double accuracy = fc.evaluate(testImages, testLabels);
    cout << "\nFC Network Results:\n";
    cout << "Training Time: " << duration_cast<seconds>(stop-start).count() << "s\n";
    cout << "Test Accuracy: " << accuracy * 100 << "%\n";
}

void runCNN(const vector<vector<double>>& trainImages,
           const vector<uint8_t>& trainLabels,
           const vector<vector<double>>& testImages,
           const vector<uint8_t>& testLabels) {
    cout << "\n=== Training Convolutional Network ===\n";
    CNN cnn;
    
    auto start = high_resolution_clock::now();
    cnn.train(trainImages, trainLabels, 15, 0.005, 0.98, 64);
    auto stop = high_resolution_clock::now();
    
    double accuracy = cnn.evaluate(testImages, testLabels);
    cout << "\nCNN Results:\n";
    cout << "Training Time: " << duration_cast<seconds>(stop-start).count() << "s\n";
    cout << "Test Accuracy: " << accuracy * 100 << "%\n";
}

int main() {
    cout << "Loading MNIST dataset...\n";
    auto trainImages = MNISTReader::readImages("archive/train-images.idx3-ubyte");
    auto trainLabels = MNISTReader::readLabels("archive/train-labels.idx1-ubyte");
    auto testImages = MNISTReader::readImages("archive/t10k-images.idx3-ubyte");
    auto testLabels = MNISTReader::readLabels("archive/t10k-labels.idx1-ubyte");

    MNISTReader::normalizeImages(trainImages);
    MNISTReader::normalizeImages(testImages);

    runFCNetwork(trainImages, trainLabels, testImages, testLabels);
    runCNN(trainImages, trainLabels, testImages, testLabels);

    return 0;
}
