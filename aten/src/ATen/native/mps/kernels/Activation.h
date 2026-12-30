#pragma once

// Scalar params are kept at opmath (float) precision for every input dtype,
// matching the CPU and CUDA kernels. ThresholdParams keeps threshold at
// opmath_type<T> and value in T, as the CPU and CUDA kernels do.
struct ELUParams {
  float alpha;
  float scale;
  float input_scale;
};

struct ELUBackwardParams {
  float alpha;
  float scale;
  float input_scale;
  bool is_result;
};

struct SoftplusParams {
  float beta;
  float threshold;
};

struct HardtanhParams {
  float min_val;
  float max_val;
};

template <typename T, typename U>
struct ThresholdParams {
  U threshold;
  T value;
};
