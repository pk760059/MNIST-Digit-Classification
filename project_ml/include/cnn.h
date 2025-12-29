#ifndef CNN_H
#define CNN_H

#include <vector>
#include <cstdint>
#include <random>

class CNN {
public:
    CNN();
    void train(const std::vector<std::vector<double>>& images,
              const std::vector<uint8_t>& labels,
              int epochs, double learningRate, 
              double decayRate=0.98, int batchSize=64);
    double evaluate(const std::vector<std::vector<double>>& testImages,
                  const std::vector<uint8_t>& testLabels);
private:
    // Architecture
    static const int numFilters = 16;
    static const int filterSize = 5;
    static const int poolSize = 2;
    static const double l2Lambda;
    
    // Network parameters
    std::vector<std::vector<std::vector<double>>> convFilters;
    std::vector<double> convBiases;
    std::vector<std::vector<double>> fcWeights;
    std::vector<double> fcBiases;
    std::mt19937 gen;

    // Helper functions
    void initializeWeights();
    std::vector<std::vector<double>> conv2D(const std::vector<std::vector<double>>& input);
    std::vector<std::vector<double>> maxPool(const std::vector<std::vector<double>>& input);
    std::vector<double> flatten(const std::vector<std::vector<double>>& input);
    double relu(double x);
    double reluDerivative(double x);
    std::vector<double> softmax(const std::vector<double>& x);
    void forward(const std::vector<std::vector<double>>& image,
                std::vector<std::vector<double>>& convOut,
                std::vector<std::vector<double>>& poolOut,
                std::vector<double>& output);
    void backward(const std::vector<std::vector<double>>& image,
                 const std::vector<double>& target,
                 double learningRate);
};

#endif