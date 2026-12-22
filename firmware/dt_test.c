#include <stdio.h>
//#include "wildfire_model.h"
#include <math.h>
#include <string.h>
#include <stdbool.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h" // ADDED: Required for ESP_LOGW

#define MAX_NODES 10
#define DEBOUNCE_CYCLES 3
#define MAC_SIZE 6   // ADDED: Required for mac array
// ADDED: TinyML Feature Engineering Constants
#define WF_WINDOW_SIZE 60
#define WF_NUM_FEATURES 18
#define WF_ROLL_STEPS 5
#define WF_BASELINE_ALPHA 0.00554017f // 2.0 / (360 + 1)

static const char* TAG_MAIN = "DT_NODE"; // ADDED: Required for logging

// ADDED: Declare the external C++ wrapper function
extern int execute_decision_tree(float* features);

typedef struct {
    uint8_t mac[6];
    int total_readings;
    float temp_base;
    float raw_history[7][WF_ROLL_STEPS]; // Using the same roll steps (e.g., 2)
    int history_idx;
    int alarm_debounce;
    // NOTE: cnn_input matrix is removed because DT does not need a 12-step int8 history!
} NodeState;

static void process_live_reading(NodeState* node, float temp, float hum, float pres, float gas, uint16_t pm25, uint16_t pm10, float w_spd, float w_dir, const uint8_t* mac) {
    memcpy(node->mac, mac, MAC_SIZE);
    
    // 1. Derived Features
    float gas_log = logf(gas > 0 ? gas : 1.0f);
    float rad = w_dir * (M_PI / 180.0f);
    float w_dir_sin = sinf(rad);
    float w_dir_cos = cosf(rad);
    
    float pm10_safe = (pm10 < 0.01f) ? 0.01f : pm10;
    float pm_fine_ratio = fminf((float)pm25 / pm10_safe, 1.0f);
    
    // 2. Dynamic Baseline (EMA) & Heat Spike
    float temp_for_base = fminf(temp, 40.0f);
    if (node->total_readings == 0) {
        node->temp_base = temp_for_base;
    } else {
        node->temp_base += WF_BASELINE_ALPHA * (temp_for_base - node->temp_base);
    }
    float temp_rise = temp - node->temp_base;

    // 3. Circular Buffer update
    float current_raw[7] = {temp, hum, pres, gas_log, (float)pm25, (float)pm10, w_spd};
    for (int i = 0; i < 7; i++) {
        node->raw_history[i][node->history_idx] = current_raw[i];
    }
    
    int oldest_idx = (node->history_idx + 1) % WF_ROLL_STEPS;
    float features[WF_NUM_FEATURES];
    int f_idx = 0;
    
    // Rolling Average & Rate of Change
    for (int i = 0; i < 7; i++) {
        float sum = 0;
        for (int j = 0; j < WF_ROLL_STEPS; j++) sum += node->raw_history[i][j];
        features[f_idx++] = sum / WF_ROLL_STEPS;
        features[f_idx++] = current_raw[i] - node->raw_history[i][oldest_idx];
    }
    
    features[f_idx++] = temp_rise;
    features[f_idx++] = pm_fine_ratio;
    features[f_idx++] = w_dir_sin;
    features[f_idx++] = w_dir_cos;
    
    node->history_idx = oldest_idx;
    node->total_readings++;

    // 4. Decision Tree Prediction Execution (No quantization needed)
    if (node->total_readings >= WF_WINDOW_SIZE) {
        
        // Pass the raw float array into the C-wrapper bridge
        int is_fire = execute_decision_tree(features); 
        
        // Absolute noise gate
        if (temp < 40.0f && pm25 < 20) is_fire = 0; 

        // Debounce Filter
        if (is_fire == 1) {
            node->alarm_debounce++;
            if (node->alarm_debounce >= DEBOUNCE_CYCLES) {
                char alert_msg[128];
                snprintf(alert_msg, sizeof(alert_msg), "🚨 WILDFIRE CONFIRMED AT NODE %02X:%02X:%02X:%02X:%02X:%02X! (Model: Decision Tree)",
                         node->mac[0], node->mac[1], node->mac[2], node->mac[3], node->mac[4], node->mac[5]);
                ESP_LOGW(TAG_MAIN, "%s", alert_msg);
                //mqtt_publish_reading(alert_msg);
            }
        } else {
            node->alarm_debounce = 0;
        }
    }
}

void app_main(void) {
    printf("Initializing TinyML Gateway...\n");
    // REMOVE OR COMMENT OUT: setup_inference_engine(); 
    printf("Model loaded successfully.\n");
    
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}