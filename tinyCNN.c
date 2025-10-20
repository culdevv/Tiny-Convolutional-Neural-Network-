#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// ====================
// Hàm load file .bin (trọng số)
// ====================
float* load_bin(const char* filename, size_t size) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        printf("Không mở được file %s\n", filename);
        exit(1);
    }
    float* buffer = (float*)malloc(size * sizeof(float));
    fread(buffer, sizeof(float), size, f);
    fclose(f);
    return buffer;
}

// ====================
// Hàm đọc 1 ảnh CIFAR-10 (RGB interleaved chuẩn Keras)
// ====================
int load_cifar10_image(const char* filename, int index, float* image, int* label) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        printf("Không mở được file %s\n", filename);
        return -1;
    }

    int record_size = 1 + 32*32*3;
    if (fseek(f, index * record_size, SEEK_SET) != 0) {
        printf("Seek lỗi!\n");
        fclose(f);
        return -1;
    }

    unsigned char buf[3073];
    fread(buf, 1, record_size, f);
    fclose(f);

    *label = buf[0];  // byte đầu tiên là nhãn

    // CIFAR-10 binary: [1024R][1024G][1024B]
    for (int p = 0; p < 32*32; p++) {
        int r = buf[1 + p];
        int g = buf[1 + 1024 + p];
        int b = buf[1 + 2048 + p];

        image[p*3 + 0] = r / 255.0f;
        image[p*3 + 1] = g / 255.0f;
        image[p*3 + 2] = b / 255.0f;
    }
    return 0;
}

// ====================
// Các hàm toán học CNN
// ====================
void relu(float* data, int size) {
    for (int i = 0; i < size; i++) if (data[i] < 0) data[i] = 0;
}

void softmax(float* x, int n) {
    float max_val = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

void batchnorm(float* data, int H, int W, int C,
               float* gamma, float* beta, float* mean, float* var, float eps) {
    for (int c = 0; c < C; c++) {
        float g = gamma[c];
        float b = beta[c];
        float m = mean[c];
        float v = var[c];
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                int idx = (h*W + w)*C + c;
                float norm = (data[idx] - m) / sqrtf(v + eps);
                data[idx] = g * norm + b;
            }
        }
    }
}

// ====================
// Conv2D stride=1, padding=1
// ====================
void conv2d(float* input, int H, int W, int Cin,
            float* kernel, int Kh, int Kw, int Cout,
            float* bias,
            float* output, int Hout, int Wout) {

    int pad_h = Kh / 2;
    int pad_w = Kw / 2;

    for (int co = 0; co < Cout; co++) {
        for (int h = 0; h < Hout; h++) {
            for (int w = 0; w < Wout; w++) {
                float sum = bias[co];
                for (int ci = 0; ci < Cin; ci++) {
                    for (int kh = 0; kh < Kh; kh++) {
                        for (int kw = 0; kw < Kw; kw++) {
                            int ih = h + kh - pad_h;
                            int iw = w + kw - pad_w;
                            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                int idx_in = (ih * W + iw) * Cin + ci;
                                int idx_k  = ((kh * Kw + kw) * Cin + ci) * Cout + co;
                                sum += input[idx_in] * kernel[idx_k];
                            }
                        }
                    }
                }
                output[(h * Wout + w) * Cout + co] = sum;
            }
        }
    }
}

// ====================
// MaxPool 2x2 stride=2
// ====================
void maxpool2d(float* input, int H, int W, int C,
               float* output, int Hout, int Wout) {
    for (int c = 0; c < C; c++) {
        for (int h = 0; h < Hout; h++) {
            for (int w = 0; w < Wout; w++) {
                float maxv = -1e9;
                for (int kh = 0; kh < 2; kh++) {
                    for (int kw = 0; kw < 2; kw++) {
                        int ih = h*2 + kh;
                        int iw = w*2 + kw;
                        float v = input[(ih*W + iw)*C + c];
                        if (v > maxv) maxv = v;
                    }
                }
                output[(h*Wout + w)*C + c] = maxv;
            }
        }
    }
}

// ====================
// Dense
// ====================
void dense(float* input, int In,
           float* kernel, float* bias, int Out,
           float* output) {
    for (int o = 0; o < Out; o++) {
        float sum = bias[o];
        for (int i = 0; i < In; i++) {
            sum += input[i] * kernel[i*Out + o];
        }
        output[o] = sum;
    }
}

// ====================
// Pipeline inference cho 1 ảnh
// ====================
int infer_one(float* input,
              float* conv0_w, float* conv0_b,
              float* conv1_w, float* conv1_b,
              float* bn_g, float* bn_b, float* bn_m, float* bn_v,
              float* fc0_w, float* fc0_b,
              float* fc1_w, float* fc1_b) {

    // Conv0 + ReLU
    float* conv0_out = (float*)malloc(32*32*32*sizeof(float));
    conv2d(input, 32,32,3, conv0_w,3,3,32, conv0_b, conv0_out,32,32);
    relu(conv0_out, 32*32*32);

    // Conv1 + BN + ReLU
    float* conv1_out = (float*)malloc(32*32*64*sizeof(float));
    conv2d(conv0_out,32,32,32, conv1_w,3,3,64, conv1_b, conv1_out,32,32);
    batchnorm(conv1_out, 32, 32, 64, bn_g, bn_b, bn_m, bn_v, 1e-3f);
    relu(conv1_out, 32*32*64);
    free(conv0_out);

    // MaxPool
    float* pool_out = (float*)malloc(16*16*64*sizeof(float));
    maxpool2d(conv1_out,32,32,64, pool_out,16,16);
    free(conv1_out);

    // Flatten
    float* flat = (float*)malloc(16384*sizeof(float));
    for (int i = 0; i < 16384; i++) flat[i] = pool_out[i];
    free(pool_out);

    // Dense0 + ReLU
    float* fc0_out = (float*)malloc(128*sizeof(float));
    dense(flat,16384, fc0_w, fc0_b,128, fc0_out);
    relu(fc0_out,128);
    free(flat);

    // Dense1 + Softmax
    float* fc1_out = (float*)malloc(10*sizeof(float));
    dense(fc0_out,128, fc1_w, fc1_b,10, fc1_out);
    softmax(fc1_out,10);
    free(fc0_out);

    // Lấy nhãn dự đoán
    int pred = 0;
    float maxp = fc1_out[0];
    for (int i = 1; i < 10; i++) {
        if (fc1_out[i] > maxp) {
            maxp = fc1_out[i];
            pred = i;
        }
    }

    free(fc1_out);
    return pred;
}

// ====================
// Hàm test nhiều ảnh ngẫu nhiên để tính accuracy
// ====================
void test_accuracy(const char* test_file, int num_samples,
                   float* conv0_w, float* conv0_b,
                   float* conv1_w, float* conv1_b,
                   float* bn_g, float* bn_b, float* bn_m, float* bn_v,
                   float* fc0_w, float* fc0_b,
                   float* fc1_w, float* fc1_b,
                   const char* class_names[10]) {

    int correct = 0;
    for (int idx = 0; idx < num_samples; idx++) {
        int rand_index = rand() % 10000;  // lấy ngẫu nhiên ảnh trong tập test

        float* input = (float*)malloc(32*32*3 * sizeof(float));
        int true_label;
        if (load_cifar10_image(test_file, rand_index, input, &true_label) != 0) {
            free(input);
            continue;
        }

        int pred = infer_one(input,
                             conv0_w, conv0_b,
                             conv1_w, conv1_b,
                             bn_g, bn_b, bn_m, bn_v,
                             fc0_w, fc0_b,
                             fc1_w, fc1_b);
        free(input);

        int ok = (pred == true_label);
        if (ok) correct++;

        // In chi tiết kết quả từng test
        printf("Test #%d (Index %d): Real = %s, Pred = %s -> %s\n",
               idx, rand_index,
               class_names[true_label], class_names[pred],
               ok ? "CORRECT" : "WRONG");
    }

    printf(">>> Accuracy with %d images test  = %.2f%%\n",
           num_samples, (correct * 100.0f) / num_samples);
}

// ====================
// Main
// ====================
int main() {
    srand(time(NULL));

    const char* class_names[10] = {
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    };

    // === Load weights ===
    float* conv0_w = load_bin("weights_bin/layer0_param0.bin", 3*3*3*32);
    float* conv0_b = load_bin("weights_bin/layer0_param1.bin", 32);

    float* conv1_w = load_bin("weights_bin/layer1_param0.bin", 3*3*32*64);
    float* conv1_b = load_bin("weights_bin/layer1_param1.bin", 64);

    float* bn_g = load_bin("weights_bin/layer2_param0.bin", 64); // 64 gamma
    float* bn_b = load_bin("weights_bin/layer2_param1.bin", 64); // 64 beta
    float* bn_m = load_bin("weights_bin/layer2_param2.bin", 64); // 64 moving mean
    float* bn_v = load_bin("weights_bin/layer2_param3.bin", 64); // 64 moving variance

    float* fc0_w = load_bin("weights_bin/layer5_param0.bin", 16384*128);
    float* fc0_b = load_bin("weights_bin/layer5_param1.bin", 128);

    float* fc1_w = load_bin("weights_bin/layer6_param0.bin", 128*10);
    float* fc1_b = load_bin("weights_bin/layer6_param1.bin", 10);

  
    test_accuracy("cifar-10-batches-bin/test_batch.bin", 500,
                  conv0_w, conv0_b,
                  conv1_w, conv1_b,
                  bn_g, bn_b, bn_m, bn_v,
                  fc0_w, fc0_b,
                  fc1_w, fc1_b,
                  class_names);

    return 0;
}
