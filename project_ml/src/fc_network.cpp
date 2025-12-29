#include "fc_network.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <numeric>

FCNetwork::FCNetwork(int inputSize, int hiddenSize, int outputSize, double l2)
    : inputSize(inputSize), hiddenSize(hiddenSize), outputSize(outputSize), 
      l2Lambda(l2), gen(std::random_device{}()) {
    weightsIH.resize(hiddenSize, std::vector<double>(inputSize));
    weightsHO.resize(outputSize, std::vector<double>(hiddenSize));
    biasH.resize(hiddenSize);
    biasO.resize(outputSize);
    initializeWeights();
}

void FCNetwork::initializeWeights() {
    double stddevIH = sqrt(2.0 / inputSize);
    double stddevHO = sqrt(2.0 / hiddenSize);
    std::normal_distribution<double> distIH(0.0, stddevIH);
    std::normal_distribution<double> distHO(0.0, stddevHO);

    for (auto& row : weightsIH) {
        for (auto& w : row) w = distIH(gen) * 0.1;
    }
    for (auto& row : weightsHO) {
        for (auto& w : row) w = distHO(gen) * 0.1;
    }
    std::fill(biasH.begin(), biasH.end(), 0.01);
    std::fill(biasO.begin(), biasO.end(), 0.01);
}

double FCNetwork::relu(double x) { return std::max(0.0, x); }
double FCNetwork::reluDerivative(double x) { return x > 0 ? 1.0 : 0.0; }

std::vector<double> FCNetwork::softmax(const std::vector<double>& x) {
    std::vector<double> result(x.size());
    double maxVal = *std::max_element(x.begin(), x.end());
    double sum = 0.0;

    for (size_t i = 0; i < x.size(); ++i) {
        result[i] = exp(x[i] - maxVal);
        sum += result[i];
    }

    for (auto& val : result) val /= sum;
    return result;
}

void FCNetwork::forward(const std::vector<double>& input,
                       std::vector<double>& hidden,
                       std::vector<double>& output) {
    for (int i = 0; i < hiddenSize; ++i) {
        hidden[i] = biasH[i];
        for (int j = 0; j < inputSize; ++j) {
            hidden[i] += input[j] * weightsIH[i][j];
        }
        hidden[i] = relu(hidden[i]);
    }

    for (int i = 0; i < outputSize; ++i) {
        output[i] = biasO[i];
        for (int j = 0; j < hiddenSize; ++j) {
            output[i] += hidden[j] * weightsHO[i][j];
        }
    }
    output = softmax(output);
}

void FCNetwork::backward(const std::vector<double>& input,
                        const std::vector<double>& target,
                        double learningRate) {
    std::vector<double> hidden(hiddenSize);
    std::vector<double> output(outputSize);
    forward(input, hidden, output);

    std::vector<double> outputError(outputSize);
    for (int i = 0; i < outputSize; ++i) {
        outputError[i] = output[i] - target[i];
    }

    std::vector<double> hiddenError(hiddenSize);
    for (int i = 0; i < hiddenSize; ++i) {
        double error = 0.0;
        for (int j = 0; j < outputSize; ++j) {
            error += outputError[j] * weightsHO[j][i];
        }
        hiddenError[i] = error * reluDerivative(hidden[i]);
    }

    for (int i = 0; i < outputSize; ++i) {
        for (int j = 0; j < hiddenSize; ++j) {
            weightsHO[i][j] -= learningRate * (outputError[i] * hidden[j] + l2Lambda * weightsHO[i][j]);
        }
        biasO[i] -= learningRate * outputError[i];
    }

    for (int i = 0; i < hiddenSize; ++i) {
        for (int j = 0; j < inputSize; ++j) {
            weightsIH[i][j] -= learningRate * (hiddenError[i] * input[j] + l2Lambda * weightsIH[i][j]);
        }
        biasH[i] -= learningRate * hiddenError[i];
    }
}

void FCNetwork::train(const std::vector<std::vector<double>>& images,
                     const std::vector<uint8_t>& labels,
                     int epochs, double learningRate,
                     double decayRate, int batchSize) {
    for (int epoch = 0; epoch < epochs; ++epoch) {
        double loss = 0.0;
        int correct = 0;

        for (size_t i = 0; i < images.size(); ++i) {
            std::vector<double> target(outputSize, 0.0);
            target[labels[i]] = 1.0;

            std::vector<double> hidden(hiddenSize);
            std::vector<double> output(outputSize);
            forward(images[i], hidden, output);

            loss += -log(output[labels[i]] + 1e-10);
            int predicted = std::max_element(output.begin(), output.end()) - output.begin();
            if (predicted == labels[i]) correct++;

            if (i % batchSize == 0 || i == images.size() - 1) {
                backward(images[i], target, learningRate);
            }
        }

        learningRate *= decayRate;
        std::cout << "Epoch " << epoch + 1 << " - Loss: " << loss/images.size()
                  << " - Accuracy: " << 100.0 * correct/images.size() << "%"
                  << " - LR: " << learningRate << std::endl;
    }
}

double FCNetwork::evaluate(const std::vector<std::vector<double>>& testImages,
                         const std::vector<uint8_t>& testLabels) {
    int correct = 0;
    for (size_t i = 0; i < testImages.size(); ++i) {
        std::vector<double> hidden(hiddenSize);
        std::vector<double> output(outputSize);
        forward(testImages[i], hidden, output);
        int predicted = std::max_element(output.begin(), output.end()) - output.begin();
        if (predicted == testLabels[i]) correct++;
    }
    return static_cast<double>(correct) / testImages.size();
}