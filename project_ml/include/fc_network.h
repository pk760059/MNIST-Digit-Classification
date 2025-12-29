#ifndef FC_NETWORK_H
#define FC_NETWORK_H

#include <vector>
#include <cstdint>
#include <random>

class FCNetwork {
public:
    FCNetwork(int inputSize, int hiddenSize, int outputSize, double l2=0.001);
    void train(const std::vector<std::vector<double>>& images, 
              const std::vector<uint8_t>& labels,
              int epochs, double learningRate, 
              double decayRate=0.98, int batchSize=64);
    double evaluate(const std::vector<std::vector<double>>& testImages,
                  const std::vector<uint8_t>& testLabels);
private:
    int inputSize, hiddenSize, outputSize;
    double l2Lambda;
    std::vector<std::vector<double>> weightsIH, weightsHO;
    std::vector<double> biasH, biasO;
    std::mt19937 gen;

    double relu(double x);
    double reluDerivative(double x);
    std::vector<double> softmax(const std::vector<double>& x);
    void forward(const std::vector<double>& input,
                std::vector<double>& hidden,
                std::vector<double>& output);
    void backward(const std::vector<double>& input,
                 const std::vector<double>& target,
                 double learningRate);
    void initializeWeights();
};

#endif