#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int cols = 5120;
constexpr int vocab = 248320;
constexpr int bits = 2;
constexpr int words_per_tile = 8 * bits;
constexpr size_t table_bytes = size_t(cols) * vocab * bits / 8;
constexpr int max_rows = 512;
constexpr int sets = 32;

void check(hipError_t status, const char * call) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, hipGetErrorString(status));
        std::exit(1);
    }
}
#define HIP(call) check((call), #call)

__global__ void gather_windows(const uint32_t * table, const int * ids, uint16_t * out, int row0, int count) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = blockIdx.y;
    const int id = ids[slot] - row0;
    if (id < 0 || id >= count) {
        return;
    }
    const int row = id % 16, c = col % 16;
    const uint32_t * tile = table + (size_t(id / 16) * (cols / 16) + col / 16) * words_per_tile;
    const int p = 8 * (4 * (row % 8) + (c % 8) / 2) + 4 * (row / 8) + 2 * (c / 8) + c % 2;
    const int start = ((p + 1) * bits - 16 + 256 * bits) % (256 * bits);
    const int word = start / 32, shift = start % 32;
    const uint64_t pair = (uint64_t(tile[word]) << 32) | tile[(word + 1) % words_per_tile];
    out[slot * cols + col] = uint16_t(pair >> (48 - shift));
}

uint16_t reference_window(const uint32_t * table, int row, int col) {
    const uint32_t * tile = table + (size_t(row / 16) * (cols / 16) + col / 16) * words_per_tile;
    const int r = row % 16, c = col % 16;
    const int p = (r % 8) * 32 + (c % 8 / 2) * 8 + (r / 8) * 4 + (c / 8) * 2 + c % 2;
    const int first = (p + 1) * bits - 16;
    uint16_t result = 0;
    for (int i = 0; i < 16; ++i) {
        const int bit = (first + i + 256 * bits) % (256 * bits);
        result = uint16_t((result << 1) | ((tile[bit / 32] >> (31 - bit % 32)) & 1u));
    }
    return result;
}

void print_memory(const char * stage) {
    size_t free_bytes, total_bytes;
    HIP(hipMemGetInfo(&free_bytes, &total_bytes));
    std::printf("MEM %s free=%zu total=%zu\n", stage, free_bytes, total_bytes);
}

int main(int argc, char ** argv) {
    if (argc != 4 || (std::strcmp(argv[1], "default") && std::strcmp(argv[1], "mapped"))) {
        std::fprintf(stderr, "usage: c7-host-read default|mapped MODEL OFFSET\n");
        return 2;
    }

    HIP(hipSetDevice(0));
    hipDeviceProp_t device{};
    HIP(hipGetDeviceProperties(&device, 0));
    int runtime, driver;
    HIP(hipRuntimeGetVersion(&runtime));
    HIP(hipDriverGetVersion(&driver));
    std::printf("DEVICE %s %s runtime=%d driver_api=%d host_map=%d\n",
                device.name, device.gcnArchName, runtime, driver, device.canMapHostMemory);

    int * gpu_ids;
    uint16_t * gpu_out;
    HIP(hipMalloc(&gpu_ids, sets * max_rows * sizeof(int)));
    HIP(hipMalloc(&gpu_out, max_rows * cols * sizeof(uint16_t)));
    HIP(hipMemset(gpu_out, 0, max_rows * cols * sizeof(uint16_t)));
    HIP(hipDeviceSynchronize());
    print_memory("workspace");
    uint32_t * host_table;
    const unsigned flags = std::strcmp(argv[1], "mapped") == 0 ? hipHostMallocMapped : hipHostMallocDefault;
    HIP(hipHostMalloc(&host_table, table_bytes, flags));
    std::FILE * file = std::fopen(argv[2], "rb");
    if (!file || _fseeki64(file, std::strtoll(argv[3], nullptr, 10), SEEK_SET) ||
        std::fread(host_table, 1, table_bytes, file) != table_bytes) {
        std::fprintf(stderr, "Cannot read embedding at GGUF offset %s\n", argv[3]);
        return 3;
    }
    std::fclose(file);
    void * device_table;
    HIP(hipHostGetDevicePointer(&device_table, host_table, 0));
    std::printf("TABLE mode=%s bytes=%zu same_pointer=%d explicit_device_bytes=%zu\n",
                argv[1], table_bytes, device_table == host_table,
                sets * max_rows * sizeof(int) + max_rows * cols * sizeof(uint16_t));
    print_memory("pinned");

    std::vector<int> ids(sets * max_rows);
    uint32_t state = 0x12345678;
    for (int & id : ids) {
        state = state * 1664525u + 1013904223u;
        id = int((state >> 8) % vocab);
    }
    ids[0] = vocab - 1;
    ids[1] = 0;
    ids[2] = 15;
    ids[3] = 16;
    HIP(hipMemcpy(gpu_ids, ids.data(), ids.size() * sizeof(int), hipMemcpyHostToDevice));

    const int row0 = vocab / 2;
    const uint32_t * table = static_cast<const uint32_t *>(device_table);
    const size_t band_offset = size_t(row0 / 16) * (cols / 16) * words_per_tile;
    auto launch = [&](int rows, int id_set, bool band) {
        gather_windows<<<dim3(cols / 256, rows), 256>>>(table + (band ? band_offset : 0),
            gpu_ids + id_set * max_rows, gpu_out, band ? row0 : 0, band ? vocab - row0 : vocab);
    };

    for (int rows : {1, 7, 512}) {
        for (bool band : {false, true}) {
            if (band && rows == 7) {
                ids[2] = row0 - 1;
                ids[3] = row0;
                HIP(hipMemcpy(gpu_ids, ids.data(), 7 * sizeof(int), hipMemcpyHostToDevice));
            }
            const size_t count = size_t(rows) * cols;
            std::vector<uint16_t> output(count);
            HIP(hipMemset(gpu_out, 0xff, count * sizeof(uint16_t)));
            launch(rows, 0, band);
            HIP(hipGetLastError());
            HIP(hipMemcpy(output.data(), gpu_out, count * sizeof(uint16_t), hipMemcpyDeviceToHost));
            for (int i = 0; i < rows; ++i) {
                for (int c = 0; c < cols; ++c) {
                    const uint16_t expected = band && ids[i] < row0 ? 0xffffu : reference_window(host_table, ids[i], c);
                    if (output[i * cols + c] != expected) {
                        std::fprintf(stderr, "mismatch band=%d token=%d col=%d\n", band, ids[i], c);
                        return 4;
                    }
                }
            }
            std::printf("PASS band=%d rows=%d states=%zu\n", band, rows, count);
        }
    }
    print_memory("verified");

    hipEvent_t start, stop;
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&stop));
    for (int rows : {1, 7, 512}) {
        for (bool rotate : {false, true}) {
            std::vector<float> us;
            constexpr int batch = 64;
            launch(rows, 0, false);
            for (int repeat = 0; repeat < 9; ++repeat) {
                HIP(hipEventRecord(start));
                for (int k = 0; k < batch; ++k) {
                    launch(rows, rotate ? k % sets : 0, false);
                }
                HIP(hipGetLastError());
                HIP(hipEventRecord(stop));
                HIP(hipEventSynchronize(stop));
                float elapsed;
                HIP(hipEventElapsedTime(&elapsed, start, stop));
                us.push_back(elapsed * 1000.f / batch);
            }
            std::sort(us.begin(), us.end());
            std::printf("PERF rows=%d ids=%s median_us=%.2f min_us=%.2f max_us=%.2f\n",
                        rows, rotate ? "32sets" : "fixed", us[4], us.front(), us.back());
        }
    }
    HIP(hipEventDestroy(stop));
    HIP(hipEventDestroy(start));
    HIP(hipHostFree(host_table));
    HIP(hipFree(gpu_out));
    HIP(hipFree(gpu_ids));
}
