#include <iostream>
#include <fstream>
#include <random>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cassert>

//#include <sycl/sycl.hpp>
#include "processFileData.h"
#include "medianFilter.h"
#include "medianFilterSIMD.h"
#include "medianFilterCUDA.h"
//using namespace sycl;


//For 1D filter
const size_t data_size = 50000000;//размер массива [500 - 500000000]
//For 2D filter
const size_t width = 5000;
const size_t height = 5000;
const float noise_level = 0.5f;//шум (0.2f / 0)
const float outlier = 1.0f;//выбросы (0.3f / 1.0f)
const size_t outlier_step = 12;//шаг выбросов (0 / 24)

void compare_1D() {
    auto original_data = generate_test_data(data_size, noise_level, outlier, outlier_step);

    //ОДНОПОТОЧНАЯ ВЕРСИЯ
    std::vector<float> filtered_data(data_size);

    auto start1 = std::chrono::high_resolution_clock::now();
    MedianFilter::median_filter_7(original_data.data(), filtered_data.data(), data_size);
    auto end1 = std::chrono::high_resolution_clock::now();
    auto duration1 = std::chrono::duration_cast<std::chrono::milliseconds>(end1 - start1);
    std::cout << "Single thread version: " << duration1.count() << " ms" << std::endl;

    //write_array_to_file("csv/filtered_data.csv", original_data.data(), filtered_data.data(), data_size);


    //GPU ВЕРСИЯ
    std::vector<float> filtered_data_gpu(data_size);

    auto start2 = std::chrono::high_resolution_clock::now();
    MedianFilterCUDA::median_filter_7(original_data.data(), filtered_data_gpu.data(), data_size);
    auto end2 = std::chrono::high_resolution_clock::now();
    auto duration2 = std::chrono::duration_cast<std::chrono::milliseconds>(end2 - start2);
    std::cout << "GPU version: " << duration2.count() << " ms" << std::endl;

    //write_array_to_file("csv/filtered_data_gpu.csv", original_data.data(), filtered_data_gpu.data(), data_size);


    //SIMD ВЕРСИЯ
    std::vector<float> filtered_data_simd(data_size);

    auto start3 = std::chrono::high_resolution_clock::now();
    MedianFilterSIMD::median_filter_7(original_data.data(), filtered_data_simd.data(), data_size);
    auto end3 = std::chrono::high_resolution_clock::now();
    auto duration3 = std::chrono::duration_cast<std::chrono::milliseconds>(end3 - start3);
    std::cout << "SIMD version: " << duration3.count() << " ms" << std::endl;

    //write_array_to_file("csv/filtered_data_simd.csv", original_data.data(), filtered_data_simd.data(), data_size);


    assert(compare_data(filtered_data.data(), filtered_data_simd.data(), data_size));
    assert(compare_data(filtered_data.data(), filtered_data_gpu.data(), data_size));
    std::cout << "Filtered 1D data is equal!" << std::endl;
}
void compare_2D() {
    auto original_data = generate_test_data_2D(width, height, noise_level, outlier, outlier_step);

    //ОДНОПОТОЧНАЯ ВЕРСИЯ
    uint8_t* filtered_data = new uint8_t[width * height];

    auto start1 = std::chrono::high_resolution_clock::now();
    MedianFilter::median_filter_3x3(original_data, filtered_data, width, height, width);
    auto end1 = std::chrono::high_resolution_clock::now();
    auto duration1 = std::chrono::duration_cast<std::chrono::milliseconds>(end1 - start1);
    std::cout << "Single thread version: " << duration1.count() << " ms" << std::endl;

    //write_array_to_file("csv/filtered_data.csv", original_data.data(), filtered_data.data(), data_size);


    //GPU ВЕРСИЯ
    uint8_t* filtered_data_gpu = new uint8_t[width * height];

    auto start2 = std::chrono::high_resolution_clock::now();
    MedianFilterCUDA::median_filter_3x3(original_data, filtered_data_gpu, width, height, width);
    auto end2 = std::chrono::high_resolution_clock::now();
    auto duration2 = std::chrono::duration_cast<std::chrono::milliseconds>(end2 - start2);
    std::cout << "GPU version: " << duration2.count() << " ms" << std::endl;

    ////////write_array_to_file("csv/filtered_data_gpu.csv", original_data.data(), filtered_data_gpu.data(), data_size);


    //SIMD ВЕРСИЯ
    uint8_t* filtered_data_simd = new uint8_t[width * height];

    auto start3 = std::chrono::high_resolution_clock::now();
    MedianFilterSIMD::median_filter_3x3(original_data, filtered_data_simd, width, height, width);
    auto end3 = std::chrono::high_resolution_clock::now();
    auto duration3 = std::chrono::duration_cast<std::chrono::milliseconds>(end3 - start3);
    std::cout << "SIMD version: " << duration3.count() << " ms" << std::endl;

    ////////write_array_to_file("csv/filtered_data_simd.csv", original_data.data(), filtered_data_simd.data(), data_size);


    assert(compare_data(filtered_data, filtered_data_simd, width, height));
    assert(compare_data(filtered_data, filtered_data_gpu, width, height));
    std::cout << "Filtered 2D data is equal!" << std::endl;
}

int main() {
    //compare_1D();
    compare_2D();

    return 0;
}