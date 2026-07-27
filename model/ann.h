#ifndef ANN_H
#define ANN_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>

#define DEFAULT_LEARNING_RATE 0.1
#define DEFAULT_MAX_ITER 1000
#define DEFAULT_BATCH_SIZE 32
#define DEFAULT_VERBOSE 1
#define DEFAULT_RANDOM_SEED 42

typedef enum {
    ACTIVATION_SIGMOID,
    ACTIVATION_RELU,
    ACTIVATION_TANH
} ActivationType;

typedef struct {
    int n_input;
    int n_hidden;
    int n_output;

    double learning_rate;
    int max_iter;
    int batch_size;
    int verbose;

    unsigned int random_seed;
    bool is_trained;
    ActivationType activation;

    double* W1;
    double* b1;
    double* W2;
    double* b2;
} NeuralNetwork;

/**
 * Creates a new neural network with the specified architecture.
 * @param n_input Number of input neurons
 * @param n_hidden Number of hidden layer neurons
 * @param n_output Number of output neurons
 * @return Pointer to newly allocated NeuralNetwork, or NULL on failure
 */
NeuralNetwork* create_nn(int n_input, int n_hidden, int n_output);

/**
 * Sets neural network training parameters.
 * @param nn Pointer to NeuralNetwork
 * @param learning_rate Learning rate for gradient descent
 * @param max_iter Maximum number of training iterations
 * @param batch_size Mini-batch size for training
 * @param verbose Verbosity level (0: silent, 1: verbose)
 * @param random_seed Random seed for reproducibility
 */
void set_nn_params(NeuralNetwork* nn, double learning_rate, int max_iter,
                   int batch_size, int verbose, unsigned int random_seed);

/**
 * Sets the activation function type for the hidden layer.
 * @param nn Pointer to NeuralNetwork
 * @param activation Activation function type (SIGMOID, RELU, TANH)
 */
void set_nn_activation(NeuralNetwork* nn, ActivationType activation);

/**
 * Trains the neural network using mini-batch gradient descent with backpropagation.
 * @param nn Pointer to NeuralNetwork
 * @param X Pointer to 2D array of training features [n_samples][n_input]
 * @param y Array of training labels (0 or 1 for binary, class index for multi-class)
 * @param n_samples Number of training samples
 * @return 0 on success, -1 on failure
 */
int fit_nn(NeuralNetwork* nn, double** X, int* y, int n_samples);

/**
 * Predicts the class label for a single sample.
 * @param nn Pointer to trained NeuralNetwork
 * @param x Pointer to feature array of size n_input
 * @return Predicted class label, or -1 on error
 */
int predict_nn(NeuralNetwork* nn, double* x);

/**
 * Predicts class labels for multiple samples.
 * @param nn Pointer to trained NeuralNetwork
 * @param X Pointer to 2D array of features [n_samples][n_input]
 * @param n_samples Number of samples to predict
 * @return Pointer to array of predicted labels, or NULL on error
 */
int* predict_batch_nn(NeuralNetwork* nn, double** X, int n_samples);

/**
 * Performs k-fold cross-validation to evaluate model performance.
 * @param nn Pointer to NeuralNetwork (parameters will be copied to each fold)
 * @param X Pointer to 2D array of features [n_samples][n_input]
 * @param y Array of labels
 * @param n_samples Number of samples
 * @param k_folds Number of folds for cross-validation
 */
void cross_validate_nn(NeuralNetwork* nn, double** X, int* y, int n_samples, int k_folds);

/**
 * Saves the trained neural network to a binary file.
 * @param nn Pointer to trained NeuralNetwork
 * @param filename Path to output file
 */
void save_nn(const NeuralNetwork* nn, const char* filename);

/**
 * Loads a neural network from a binary file.
 * @param filename Path to model file
 * @return Pointer to loaded NeuralNetwork, or NULL on failure
 */
NeuralNetwork* load_nn(const char* filename);

/**
 * Frees all memory allocated for the neural network.
 * @param nn Pointer to NeuralNetwork to free
 */
void free_nn(NeuralNetwork* nn);

#endif // ANN_H