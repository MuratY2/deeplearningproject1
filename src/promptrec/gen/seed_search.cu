// The search of seed_search.c on a graphics card: same arguments, same weights file, same line of output.
// Every stage is one pass over the seeds that are left; those above its cut are written down for the next one.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Left { uint32_t seed; float q; };

__device__ __forceinline__ float noise(uint32_t seed, uint32_t cell) {
  uint32_t c0 = 0, c1 = 0, c2 = cell, c3 = 0, k0 = seed, k1 = 0;
#pragma unroll
  for (int r = 0; r < 10; r++) {
    uint64_t p0 = (uint64_t)c0 * 0xD2511F53u, p1 = (uint64_t)c2 * 0xCD9E8D57u;
    uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0, n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
    c1 = (uint32_t)p1; c3 = (uint32_t)p0; c0 = n0; c2 = n2; k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
  float u = c0 * 2.3283064365386963e-10f + 1.1641532e-10f;
  return sqrtf(-2.f * logf(u)) * sinpif(c1 * 4.6566128730773926e-10f);      // sin(2 pi c1 / 2^32)
}

__global__ void pass(const Left* in, uint32_t first, uint32_t n, const int* cell, const float* w, int from, int to, float cut, Left* out, uint32_t* left) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, me = threadIdx.x & 31;
  bool go = i < n;
  Left s = {0, 0.f};
  if (go) {
    if (in) s = in[i]; else s.seed = first + i;
    for (int k = from; k < to; k++) s.q += w[k] * noise(s.seed, cell[k]);
    go = s.q > cut;
  }
  const uint32_t all = __ballot_sync(0xffffffffu, go);                       // the 32 threads that run together take their places together
  if (!all) return;
  const uint32_t one = __ffs(all) - 1;
  uint32_t at = me == one ? atomicAdd(left, __popc(all)) : 0;
  at = __shfl_sync(0xffffffffu, at, one);
  if (go) out[at + __popc(all & ((1u << me) - 1u))] = s;
}

int main(int c, char** v) {
  FILE* f = fopen(v[1], "rb"); int S, K;
  if (!f || fread(&S, 4, 1, f) != 1 || fread(&K, 4, 1, f) != 1) return 1;
  std::vector<int> sk(S), id(K); std::vector<float> cut(S), w(K);
  for (int i = 0; i < S; i++) if (fread(&sk[i], 4, 1, f) != 1 || fread(&cut[i], 4, 1, f) != 1) return 1;
  for (int i = 0; i < K; i++) if (fread(&id[i], 4, 1, f) != 1 || fread(&w[i], 4, 1, f) != 1) return 1;
  if (sk[S - 1] != K) return 1;
  double sum = 0;
  for (int k = 0, j = 0; k < K; k++) { sum += w[k] * w[k]; while (j < S && k + 1 == sk[j]) cut[j++] *= sqrt(sum); }      // cuts in standard deviations of a wrong seed's sum
  const uint64_t lo = strtoull(v[2], 0, 10), hi = strtoull(v[3], 0, 10); const uint32_t N = 1u << 25;
  const auto t0 = std::chrono::steady_clock::now();
  int* cell; float* weight; uint32_t* count; Left* room[2];
  cudaMalloc(&cell, 4 * K); cudaMalloc(&weight, 4 * K); cudaMalloc(&count, 4);
  for (auto& r : room) if (cudaMalloc(&r, sizeof(Left) * (size_t)N) != cudaSuccess) return 2;
  cudaMemcpy(cell, id.data(), 4 * K, cudaMemcpyHostToDevice); cudaMemcpy(weight, w.data(), 4 * K, cudaMemcpyHostToDevice);
  std::vector<Left> best, some;
  for (uint64_t b = lo; b < hi; b += N) {
    uint32_t n = (uint32_t)std::min<uint64_t>(N, hi - b); const Left* in = nullptr; int from = 0;
    for (int j = 0; j < S && n; j++) {
      cudaMemset(count, 0, 4);
      pass<<<(n + 255) / 256, 256>>>(in, (uint32_t)b, n, cell, weight, from, sk[j], cut[j], room[j & 1], count);
      if (cudaMemcpy(&n, count, 4, cudaMemcpyDeviceToHost) != cudaSuccess) return 3;
      in = room[j & 1]; from = sk[j];
    }
    if (!n) continue;
    some.resize(n);
    if (cudaMemcpy(some.data(), in, sizeof(Left) * (size_t)n, cudaMemcpyDeviceToHost) != cudaSuccess) return 3;
    best.insert(best.end(), some.begin(), some.end());
    const size_t keep = std::min<size_t>(5, best.size());
    std::partial_sort(best.begin(), best.begin() + keep, best.end(), [](const Left& x, const Left& y) { return x.q > y.q; });
    best.resize(keep);
  }
  const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("%.1f s, %.1f M seeds/s |", t, (hi - lo) / t / 1e6);
  for (size_t j = 0; j < 5; j++) printf(" %u:%.2f", j < best.size() ? best[j].seed : 0u, j < best.size() ? best[j].q / sqrt(sum) : -99.);
  puts("");
  return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
