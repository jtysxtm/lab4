#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <sstream>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__      \
                      << " : " << cudaGetErrorString(err__) << std::endl;      \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

struct Options {
    int rows = 4096;
    int cols = 4096;
    int initial_reducers = 1024;
    double density = 0.02;
    unsigned seed = 2026;
    bool check = true;
    bool dynamic_promote = false;
    std::string reducer_file;
    std::string row_file;
    bool cols_set = false;
};

static int words_for_cols(int cols) {
    return (cols + 31) / 32;
}

static void set_bit(std::uint32_t* row, int bit) {
    row[bit >> 5] |= (1u << (bit & 31));
}

static int leading_position_cpu(const std::uint32_t* row, int words) {
    for (int w = words - 1; w >= 0; --w) {
        std::uint32_t x = row[w];
        if (x != 0) {
            int bit = 31;
            while (((x >> bit) & 1u) == 0u) {
                --bit;
            }
            return w * 32 + bit;
        }
    }
    return -1;
}

static void xor_row_cpu(std::uint32_t* dst, const std::uint32_t* src, int words) {
    for (int w = 0; w < words; ++w) {
        dst[w] ^= src[w];
    }
}

static void copy_row(std::uint32_t* dst, const std::uint32_t* src, int words) {
    std::memcpy(dst, src, sizeof(std::uint32_t) * words);
}

static std::uint64_t fnv1a_hash(const std::uint32_t* data, std::size_t count) {
    std::uint64_t h = 1469598103934665603ull;
    for (std::size_t i = 0; i < count; ++i) {
        h ^= static_cast<std::uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
    return h;
}

static void generate_problem(
    std::vector<std::uint32_t>& reducers,
    std::vector<unsigned char>& has_reducer,
    std::vector<std::uint32_t>& rows,
    std::vector<int>& first,
    const Options& opt
) {
    const int words = words_for_cols(opt.cols);
    std::mt19937 rng(opt.seed);
    std::uniform_real_distribution<double> prob(0.0, 1.0);
    std::uniform_int_distribution<int> pivot_dist(opt.cols / 2, opt.cols - 1);

    reducers.assign(static_cast<std::size_t>(opt.cols) * words, 0);
    has_reducer.assign(opt.cols, 0);
    rows.assign(static_cast<std::size_t>(opt.rows) * words, 0);
    first.assign(opt.rows, -1);

    int made = 0;
    while (made < opt.initial_reducers) {
        int pivot = pivot_dist(rng);
        if (has_reducer[pivot]) {
            continue;
        }
        std::uint32_t* row = reducers.data() + static_cast<std::size_t>(pivot) * words;
        set_bit(row, pivot);
        for (int b = 0; b < pivot; ++b) {
            if (prob(rng) < opt.density) {
                set_bit(row, b);
            }
        }
        has_reducer[pivot] = 1;
        ++made;
    }

    for (int r = 0; r < opt.rows; ++r) {
        std::uint32_t* row = rows.data() + static_cast<std::size_t>(r) * words;
        int pivot = pivot_dist(rng);
        set_bit(row, pivot);
        for (int b = 0; b < pivot; ++b) {
            if (prob(rng) < opt.density) {
                set_bit(row, b);
            }
        }
        first[r] = leading_position_cpu(row, words);
    }
}

struct FileStats {
    int line_count = 0;
    int max_index = -1;
};

static FileStats scan_sparse_file(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("failed to open input file: " + path);
    }

    FileStats stats;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        int value;
        bool non_empty = false;
        while (ss >> value) {
            if (value > stats.max_index) {
                stats.max_index = value;
            }
            non_empty = true;
        }
        if (non_empty) {
            ++stats.line_count;
        }
    }
    return stats;
}

static void fill_reducers_from_file(
    const std::string& path,
    std::vector<std::uint32_t>& reducers,
    std::vector<unsigned char>& has_reducer,
    int words
) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("failed to open eliminator file: " + path);
    }

    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        int pivot;
        if (!(ss >> pivot)) {
            continue;
        }
        if (pivot < 0 || pivot >= static_cast<int>(has_reducer.size())) {
            throw std::runtime_error("eliminator pivot is outside column range");
        }

        std::uint32_t* row = reducers.data() + static_cast<std::size_t>(pivot) * words;
        set_bit(row, pivot);
        int value;
        while (ss >> value) {
            if (value < 0 || value >= static_cast<int>(has_reducer.size())) {
                throw std::runtime_error("eliminator value is outside column range");
            }
            set_bit(row, value);
        }
        has_reducer[pivot] = 1;
    }
}

static void fill_rows_from_file(
    const std::string& path,
    std::vector<std::uint32_t>& rows,
    std::vector<int>& first,
    int words,
    int cols
) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("failed to open eliminated-row file: " + path);
    }

    std::string line;
    int row_index = 0;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        int value;
        if (!(ss >> value)) {
            continue;
        }
        if (row_index >= static_cast<int>(first.size())) {
            throw std::runtime_error("eliminated-row file has more non-empty rows than expected");
        }

        std::uint32_t* row = rows.data() + static_cast<std::size_t>(row_index) * words;
        if (value < 0 || value >= cols) {
            throw std::runtime_error("eliminated-row value is outside column range");
        }
        set_bit(row, value);
        while (ss >> value) {
            if (value < 0 || value >= cols) {
                throw std::runtime_error("eliminated-row value is outside column range");
            }
            set_bit(row, value);
        }
        first[row_index] = leading_position_cpu(row, words);
        ++row_index;
    }
}

static void load_problem_from_files(
    std::vector<std::uint32_t>& reducers,
    std::vector<unsigned char>& has_reducer,
    std::vector<std::uint32_t>& rows,
    std::vector<int>& first,
    Options& opt
) {
    const std::string reducer_file = opt.reducer_file;
    const std::string row_file = opt.row_file;
    if (reducer_file.empty() || row_file.empty()) {
        throw std::runtime_error("please provide --reducer-file and --row-file for Groebner datasets");
    }

    FileStats reducer_stats = scan_sparse_file(reducer_file);
    FileStats row_stats = scan_sparse_file(row_file);
    int inferred_cols = std::max(reducer_stats.max_index, row_stats.max_index) + 1;
    if (inferred_cols <= 0) {
        throw std::runtime_error("input files contain no non-empty rows");
    }

    if (!opt.cols_set) {
        opt.cols = inferred_cols;
    } else if (opt.cols < inferred_cols) {
        throw std::runtime_error("specified --cols is smaller than max column index in input files");
    }

    opt.rows = row_stats.line_count;
    opt.initial_reducers = reducer_stats.line_count;
    const int words = words_for_cols(opt.cols);

    reducers.assign(static_cast<std::size_t>(opt.cols) * words, 0);
    has_reducer.assign(opt.cols, 0);
    rows.assign(static_cast<std::size_t>(opt.rows) * words, 0);
    first.assign(opt.rows, -1);

    fill_reducers_from_file(reducer_file, reducers, has_reducer, words);
    fill_rows_from_file(row_file, rows, first, words, opt.cols);
}

static int promote_one_cpu(
    std::uint32_t* reducers,
    unsigned char* has_reducer,
    std::uint32_t* rows,
    int* first,
    int row_count,
    int words
) {
    for (int r = 0; r < row_count; ++r) {
        int p = first[r];
        if (p >= 0 && !has_reducer[p]) {
            copy_row(reducers + static_cast<std::size_t>(p) * words,
                     rows + static_cast<std::size_t>(r) * words,
                     words);
            has_reducer[p] = 1;
            first[r] = -1;
            return 1;
        }
    }
    return 0;
}

static bool any_active_cpu(const int* first, int row_count) {
    for (int r = 0; r < row_count; ++r) {
        if (first[r] >= 0) {
            return true;
        }
    }
    return false;
}

static void cpu_batch_eliminate(
    std::vector<std::uint32_t>& reducers,
    std::vector<unsigned char>& has_reducer,
    std::vector<std::uint32_t>& rows,
    std::vector<int>& first,
    int cols
) {
    const int row_count = static_cast<int>(first.size());
    const int words = words_for_cols(cols);

    while (any_active_cpu(first.data(), row_count)) {
        for (int r = 0; r < row_count; ++r) {
            int p = first[r];
            if (p >= 0 && has_reducer[p]) {
                xor_row_cpu(rows.data() + static_cast<std::size_t>(r) * words,
                            reducers.data() + static_cast<std::size_t>(p) * words,
                            words);
                first[r] = leading_position_cpu(rows.data() + static_cast<std::size_t>(r) * words, words);
            }
        }
        promote_one_cpu(reducers.data(), has_reducer.data(), rows.data(), first.data(), row_count, words);
    }
}

static void cpu_fixed_reduce(
    std::vector<std::uint32_t>& reducers,
    const std::vector<unsigned char>& has_reducer,
    std::vector<std::uint32_t>& rows,
    std::vector<int>& first,
    int cols
) {
    const int row_count = static_cast<int>(first.size());
    const int words = words_for_cols(cols);

    for (int r = 0; r < row_count; ++r) {
        while (first[r] >= 0 && has_reducer[first[r]]) {
            int p = first[r];
            xor_row_cpu(rows.data() + static_cast<std::size_t>(r) * words,
                        reducers.data() + static_cast<std::size_t>(p) * words,
                        words);
            first[r] = leading_position_cpu(rows.data() + static_cast<std::size_t>(r) * words, words);
        }
    }
}

__device__ int leading_position_device(const std::uint32_t* row, int words) {
    for (int w = words - 1; w >= 0; --w) {
        std::uint32_t x = row[w];
        if (x != 0) {
            return w * 32 + (31 - __clz(x));
        }
    }
    return -1;
}

__global__ void reduce_rows_kernel(
    std::uint32_t* rows,
    const std::uint32_t* reducers,
    const unsigned char* has_reducer,
    int* first,
    int row_count,
    int words
) {
    int r = blockIdx.x;
    if (r >= row_count) {
        return;
    }

    int p = first[r];
    if (p < 0 || !has_reducer[p]) {
        return;
    }

    std::uint32_t* row = rows + static_cast<std::size_t>(r) * words;
    const std::uint32_t* reducer = reducers + static_cast<std::size_t>(p) * words;

    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        row[w] ^= reducer[w];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        first[r] = leading_position_device(row, words);
    }
}

__global__ void fixed_reduce_rows_kernel(
    std::uint32_t* rows,
    const std::uint32_t* reducers,
    const unsigned char* has_reducer,
    int* first,
    int row_count,
    int words
) {
    int r = blockIdx.x;
    if (r >= row_count) {
        return;
    }

    __shared__ int pivot;
    if (threadIdx.x == 0) {
        pivot = first[r];
    }
    __syncthreads();

    std::uint32_t* row = rows + static_cast<std::size_t>(r) * words;

    while (pivot >= 0 && has_reducer[pivot]) {
        const std::uint32_t* reducer = reducers + static_cast<std::size_t>(pivot) * words;
        for (int w = threadIdx.x; w < words; w += blockDim.x) {
            row[w] ^= reducer[w];
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            pivot = leading_position_device(row, words);
            first[r] = pivot;
        }
        __syncthreads();
    }
}

static void gpu_batch_eliminate(
    std::uint32_t* reducers,
    unsigned char* has_reducer,
    std::uint32_t* rows,
    int* first,
    int row_count,
    int cols
) {
    const int words = words_for_cols(cols);
    const int block_threads = 256;

    while (true) {
        reduce_rows_kernel<<<row_count, block_threads>>>(rows, reducers, has_reducer, first, row_count, words);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        int promoted = promote_one_cpu(reducers, has_reducer, rows, first, row_count, words);
        if (!promoted && !any_active_cpu(first, row_count)) {
            break;
        }
    }
}

static void gpu_fixed_reduce(
    std::uint32_t* reducers,
    unsigned char* has_reducer,
    std::uint32_t* rows,
    int* first,
    int row_count,
    int cols
) {
    const int words = words_for_cols(cols);
    const int block_threads = 256;
    fixed_reduce_rows_kernel<<<row_count, block_threads>>>(rows, reducers, has_reducer, first, row_count, words);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

static Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + name);
            }
            return argv[++i];
        };

        if (arg == "--rows") {
            opt.rows = std::atoi(need_value("--rows"));
        } else if (arg == "--cols") {
            opt.cols = std::atoi(need_value("--cols"));
            opt.cols_set = true;
        } else if (arg == "--reducers") {
            opt.initial_reducers = std::atoi(need_value("--reducers"));
        } else if (arg == "--density") {
            opt.density = std::atof(need_value("--density"));
        } else if (arg == "--seed") {
            opt.seed = static_cast<unsigned>(std::strtoul(need_value("--seed"), nullptr, 10));
        } else if (arg == "--no-check") {
            opt.check = false;
        } else if (arg == "--mode") {
            std::string mode = need_value("--mode");
            if (mode == "fixed") {
                opt.dynamic_promote = false;
            } else if (mode == "dynamic") {
                opt.dynamic_promote = true;
            } else {
                throw std::runtime_error("mode must be fixed or dynamic");
            }
        } else if (arg == "--reducer-file") {
            opt.reducer_file = need_value("--reducer-file");
        } else if (arg == "--row-file") {
            opt.row_file = need_value("--row-file");
        } else if (arg == "--help") {
            std::cout
                << "Usage: grobner_gpu_cuda [options]\n"
                << "  --rows N        eliminated rows, default 4096\n"
                << "  --cols N        columns/bits, default 4096\n"
                << "  --reducers N    initial reducers, default 1024\n"
                << "  --density P     probability for lower bits, default 0.02\n"
                << "  --seed N        random seed, default 2026\n"
                << "  --mode fixed|dynamic, default fixed\n"
                << "  --reducer-file FILE  teacher dataset eliminator file\n"
                << "  --row-file FILE      teacher dataset eliminated-row file\n"
                << "  --no-check      skip CPU reference check\n";
            std::exit(EXIT_SUCCESS);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }

    if (opt.rows <= 0 || opt.cols <= 0) {
        throw std::runtime_error("rows and cols must be positive");
    }
    if (opt.initial_reducers < 0 || opt.initial_reducers > opt.cols / 2) {
        throw std::runtime_error("reducers must be in [0, cols/2]");
    }
    if (opt.density < 0.0 || opt.density > 1.0) {
        throw std::runtime_error("density must be in [0, 1]");
    }
    return opt;
}

int main(int argc, char** argv) {
    Options opt;
    try {
        opt = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    std::vector<std::uint32_t> base_reducers;
    std::vector<unsigned char> base_has_reducer;
    std::vector<std::uint32_t> base_rows;
    std::vector<int> base_first;
    try {
        if (!opt.reducer_file.empty() || !opt.row_file.empty()) {
            load_problem_from_files(base_reducers, base_has_reducer, base_rows, base_first, opt);
        } else {
            generate_problem(base_reducers, base_has_reducer, base_rows, base_first, opt);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    const int words = words_for_cols(opt.cols);

    std::vector<std::uint32_t> cpu_reducers = base_reducers;
    std::vector<unsigned char> cpu_has_reducer = base_has_reducer;
    std::vector<std::uint32_t> cpu_rows = base_rows;
    std::vector<int> cpu_first = base_first;

    double cpu_ms = 0.0;
    std::uint64_t cpu_hash = 0;
    if (opt.check) {
        auto cpu_start = std::chrono::high_resolution_clock::now();
        if (opt.dynamic_promote) {
            cpu_batch_eliminate(cpu_reducers, cpu_has_reducer, cpu_rows, cpu_first, opt.cols);
        } else {
            cpu_fixed_reduce(cpu_reducers, cpu_has_reducer, cpu_rows, cpu_first, opt.cols);
        }
        auto cpu_end = std::chrono::high_resolution_clock::now();
        cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();
        cpu_hash = fnv1a_hash(cpu_rows.data(), cpu_rows.size()) ^ fnv1a_hash(cpu_reducers.data(), cpu_reducers.size());
    }

    std::uint32_t* gpu_reducers = nullptr;
    std::uint32_t* gpu_rows = nullptr;
    unsigned char* gpu_has_reducer = nullptr;
    int* gpu_first = nullptr;

    CUDA_CHECK(cudaMallocManaged(&gpu_reducers, sizeof(std::uint32_t) * base_reducers.size()));
    CUDA_CHECK(cudaMallocManaged(&gpu_rows, sizeof(std::uint32_t) * base_rows.size()));
    CUDA_CHECK(cudaMallocManaged(&gpu_has_reducer, sizeof(unsigned char) * base_has_reducer.size()));
    CUDA_CHECK(cudaMallocManaged(&gpu_first, sizeof(int) * base_first.size()));

    std::memcpy(gpu_reducers, base_reducers.data(), sizeof(std::uint32_t) * base_reducers.size());
    std::memcpy(gpu_rows, base_rows.data(), sizeof(std::uint32_t) * base_rows.size());
    std::memcpy(gpu_has_reducer, base_has_reducer.data(), sizeof(unsigned char) * base_has_reducer.size());
    std::memcpy(gpu_first, base_first.data(), sizeof(int) * base_first.size());
    CUDA_CHECK(cudaDeviceSynchronize());

    auto gpu_start = std::chrono::high_resolution_clock::now();
    if (opt.dynamic_promote) {
        gpu_batch_eliminate(gpu_reducers, gpu_has_reducer, gpu_rows, gpu_first, opt.rows, opt.cols);
    } else {
        gpu_fixed_reduce(gpu_reducers, gpu_has_reducer, gpu_rows, gpu_first, opt.rows, opt.cols);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto gpu_end = std::chrono::high_resolution_clock::now();
    double gpu_ms = std::chrono::duration<double, std::milli>(gpu_end - gpu_start).count();

    std::uint64_t gpu_hash =
        fnv1a_hash(gpu_rows, static_cast<std::size_t>(opt.rows) * words) ^
        fnv1a_hash(gpu_reducers, static_cast<std::size_t>(opt.cols) * words);
    bool correct = !opt.check || (cpu_hash == gpu_hash);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::cout << "device              : " << prop.name << "\n";
    std::cout << "rows                : " << opt.rows << "\n";
    std::cout << "cols(bits)          : " << opt.cols << "\n";
    std::cout << "words per row       : " << words << "\n";
    std::cout << "initial reducers    : " << opt.initial_reducers << "\n";
    std::cout << "density             : " << opt.density << "\n";
    std::cout << "mode                : " << (opt.dynamic_promote ? "dynamic" : "fixed") << "\n";
    if (!opt.reducer_file.empty()) {
        std::cout << "reducer file        : " << opt.reducer_file << "\n";
        std::cout << "row file            : " << opt.row_file << "\n";
    }
    if (opt.check) {
        std::cout << "cpu time ms         : " << std::fixed << std::setprecision(3) << cpu_ms << "\n";
    } else {
        std::cout << "cpu time ms         : skipped\n";
    }
    std::cout << "gpu time ms         : " << std::fixed << std::setprecision(3) << gpu_ms << "\n";
    if (opt.check) {
        std::cout << "speedup             : " << std::fixed << std::setprecision(3) << (cpu_ms / gpu_ms) << "\n";
    }
    std::cout << "cpu hash            : " << (opt.check ? std::to_string(cpu_hash) : "skipped") << "\n";
    std::cout << "gpu hash            : " << gpu_hash << "\n";
    std::cout << "correct             : " << (correct ? "true" : "false") << "\n";

    CUDA_CHECK(cudaFree(gpu_reducers));
    CUDA_CHECK(cudaFree(gpu_rows));
    CUDA_CHECK(cudaFree(gpu_has_reducer));
    CUDA_CHECK(cudaFree(gpu_first));

    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
