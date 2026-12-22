#include "decision_tree_model.h"

// Expose this function via a standard C interface
extern "C" {
    int execute_decision_tree(float* features);
}

int execute_decision_tree(float* features) {
    // Change from DecisionTreeClassifier to DecisionTree:
    Eloquent::ML::Port::DecisionTree dt_model; 
    return dt_model.predict(features);
}