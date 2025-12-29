#include "cnn.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <numeric>

const double CNN::l2Lambda = 0.001;

CNN::CNN() : gen(std::random_device{}()) {
    convFilters.resize(numFilters, 
        std::vector<std::vector<double>>(filterSize, 
        std::vector<double>(filterSize)));
    convBiases.resize(numFilters);
    
    int fcInputSize = 12 * 12 * numFilters;
    fcWeights.resize(10, std::vector<double>(fcInputSize));
    fcBiases.resize(10);
    
    initializeWeights();
}

void CNN::initializeWeights() {
    double stddevConv = sqrt(2.0 / (filterSize * filterSize * 1));
    std::normal_distribution<double> distConv(0.0, stddevConv);
    
    for (auto& filter : convFilters) {
        for (auto& row : filter) {
            for (auto& val : row) {
                val = distConv(gen) * 0.1;
            }
        }
    }
    std::fill(convBiases.begin(), convBiases.end(), 0.0);
    
    double stddevFC = sqrt(2.0 / (12 * 12 * numFilters));
    std::normal_distribution<double> distFC(0.0, stddevFC);
    
    for (auto& row : fcWeights) {
        for (auto& w : row) {
            w = distFC(gen) * 0.1;
        }
    }
    std::fill(fcBiases.begin(), fcBiases.end(), 0.0);
}

std::vector<std::vector<double>> CNN::conv2D(const std::vector<std::vector<double>>& input) {
    int outputSize = input.size() - filterSize + 1;
    std::vector<std::vector<double>> output(outputSize, std::vector<double>(outputSize));

    for (int f = 0; f < numFilters; ++f) {
        for (int i = 0; i < outputSize; ++i) {
            for (int j = 0; j < outputSize; ++j) {
                double sum = convBiases[f];
                for (int fi = 0; fi < filterSize; ++fi) {
                    for (int fj = 0; fj < filterSize; ++fj) {
                        sum += input[i+fi][j+fj] * convFilters[f][fi][fj];
                    }
                }
                output[i][j] = relu(sum);
            }
        }
    }
    return output;
}

std::vector<std::vector<double>> CNN::maxPool(const std::vector<std::vector<double>>& input) {
    int outputSize = input.size() / poolSize;
    std::vector<std::vector<double>> output(outputSize, std::vector<double>(outputSize));

    for (int i = 0; i < outputSize; ++i) {
        for (int j = 0; j < outputSize; ++j) {
            double maxVal = -INFINITY;
            for (int pi = 0; pi < poolSize; ++pi) {
                for (int pj = 0; pj < poolSize; ++pj) {
                    maxVal = std::max(maxVal, input[i*poolSize+pi][j*poolSize+pj]);
                }
            }
            output[i][j] = maxVal;
        }
    }
    return output;
}

std::vector<double> CNN::flatten(const std::vector<std::vector<double>>& input) {
    std::vector<double> flat;
    for (const auto& row : input) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

double CNN::relu(double x) { return std::max(0.0, x); }
double CNN::reluDerivative(double x) { return x > 0 ? 1.0 : 0.0; }

std::vector<double> CNN::softmax(const std::vector<double>& x) {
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

void CNN::forward(const std::vector<std::vector<double>>& image,
                 std::vector<std::vector<double>>& convOut,
                 std::vector<std::vector<double>>& poolOut,
                 std::vector<double>& output) {
    convOut = conv2D(image);
    poolOut = maxPool(convOut);
    auto flat = flatten(poolOut);

    output.resize(10);
    for (int i = 0; i < 10; ++i) {
        output[i] = fcBiases[i];
        for (size_t j = 0; j < flat.size(); ++j) {
            output[i] += flat[j] * fcWeights[i][j];
        }
    }
    output = softmax(output);
}

void CNN::backward(const std::vector<std::vector<double>>& image,
                  const std::vector<double>& target,
                  double learningRate) {
    std::vector<std::vector<double>> convOut, poolOut;
    std::vector<double> output;
    forward(image, convOut, poolOut, output);

    std::vector<double> outputError(10);
    for (int i = 0; i < 10; ++i) {
        outputError[i] = output[i] - target[i];
    }

    auto flat = flatten(poolOut);
    std::vector<double> fcGrad(flat.size(), 0.0);
    for (int i = 0; i < 10; ++i) {
        for (size_t j = 0; j < flat.size(); ++j) {
            fcGrad[j] += outputError[i] * fcWeights[i][j];
            fcWeights[i][j] -= learningRate * (outputError[i] * flat[j] + l2Lambda * fcWeights[i][j]);
        }
        fcBiases[i] -= learningRate * outputError[i];
    }

    std::vector<std::vector<double>> poolGrad(poolOut.size(), 
                                            std::vector<double>(poolOut[0].size(), 0.0));
    size_t idx = 0;
    for (size_t i = 0; i < poolOut.size(); ++i) {
        for (size_t j = 0; j < poolOut[0].size(); ++j) {
            poolGrad[i][j] = fcGrad[idx++];
        }
    }

    std::vector<std::vector<std::vector<double>>> convFiltersGrad(
        numFilters, 
        std::vector<std::vector<double>>(filterSize, 
        std::vector<double>(filterSize, 0.0)));
    std::vector<double> convBiasesGrad(numFilters, 0.0);

    for (int f = 0; f < numFilters; ++f) {
        for (int fi = 0; fi < filterSize; ++fi) {
            for (int fj = 0; fj < filterSize; ++fj) {
                double grad = 0.0;
                for (size_t i = 0; i < convOut.size(); ++i) {
                    for (size_t j = 0; j < convOut[0].size(); ++j) {
                        if (convOut[i][j] > 0) {
                            grad += image[i+fi][j+fj] * poolGrad[i/poolSize][j/poolSize];
                        }
                    }
                }
                convFilters[f][fi][fj] -= learningRate * (grad + l2Lambda * convFilters[f][fi][fj]);
            }
        }
    }
}

void CNN::train(const std::vector<std::vector<double>>& images,
               const std::vector<uint8_t>& labels,
               int epochs, double learningRate,
               double decayRate, int batchSize) {
    for (int epoch = 0; epoch < epochs; ++epoch) {
        double loss = 0.0;
        int correct = 0;

        for (size_t i = 0; i < images.size(); ++i) {
            std::vector<std::vector<double>> image(28, std::vector<double>(28));
            for (int y = 0; y < 28; ++y) {
                for (int x = 0; x < 28; ++x) {
                    image[y][x] = images[i][y*28 + x];
                }
            }

            std::vector<double> target(10, 0.0);
            target[labels[i]] = 1.0;

            std::vector<std::vector<double>> convOut, poolOut;
            std::vector<double> output;
            forward(image, convOut, poolOut, output);

            loss += -log(output[labels[i]] + 1e-10);
            int predicted = std::max_element(output.begin(), output.end()) - output.begin();
            if (predicted == labels[i]) correct++;

            if (i % batchSize == 0 || i == images.size() - 1) {
                backward(image, target, learningRate);
            }
        }

        learningRate *= decayRate;
        std::cout << "Epoch " << epoch + 1 << " - Loss: " << loss/images.size()
                  << " - Accuracy: " << 100.0 * correct/images.size() << "%"
                  << " - LR: " << learningRate << std::endl;
    }
}

double CNN::evaluate(const std::vector<std::vector<double>>& testImages,
                    const std::vector<uint8_t>& testLabels) {
    int correct = 0;
    for (size_t i = 0; i < testImages.size(); ++i) {
        std::vector<std::vector<double>> image(28, std::vector<double>(28));
        for (int y = 0; y < 28; ++y) {
            for (int x = 0; x < 28; ++x) {
                image[y][x] = testImages[i][y*28 + x];
            }
        }

        std::vector<std::vector<double>> convOut, poolOut;
        std::vector<double> output;
        forward(image, convOut, poolOut, output);

        int predicted = std::max_element(output.begin(), output.end()) - output.begin();
        if (predicted == testLabels[i]) correct++;
    }
    return static_cast<double>(correct) / testImages.size();
}