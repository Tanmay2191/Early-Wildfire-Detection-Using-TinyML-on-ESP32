#include "wildfire_model.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* model_input = nullptr;
TfLiteTensor* model_output = nullptr;

constexpr int kTensorArenaSize = 12 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

// Expose these functions via a standard C interface
extern "C" {
    void setup_inference_engine();
    float execute_fire_prediction(int8_t* cnn_input_matrix);
}

void setup_inference_engine() {
    tflite::InitializeTarget();
    model = tflite::GetModel(wildfire_model);

    static tflite::MicroMutableOpResolver<6> resolver;
    resolver.AddConv2D();      // Changed from AddConv1D
    resolver.AddMaxPool2D();   // Changed from AddMaxPooling1D
    resolver.AddReshape();
    resolver.AddFullyConnected();
    resolver.AddLogistic();
    resolver.AddQuantize();

    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;
    interpreter->AllocateTensors();

    model_input = interpreter->input(0);
    model_output = interpreter->output(0);
}

float execute_fire_prediction(int8_t* cnn_input_matrix) {
    // Copy the C array passed from main.c directly into the TFLM tensor
    memcpy(model_input->data.int8, cnn_input_matrix, WF_WINDOW_SIZE * WF_NUM_FEATURES);
    
    interpreter->Invoke();
    
    // De-quantize back to a probability float
    int8_t q_output = model_output->data.int8[0];
    return (q_output - WF_OUTPUT_ZERO_POINT) * WF_OUTPUT_SCALE;
}