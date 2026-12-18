/*
 * Copyright 2024-2026 CEA (www.cea.fr)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// The C headers outside the two forms, for their macros: an import brings no macro.
#include <cstdio>         // stderr, std::fprintf (main's catch)
#include <sys/resource.h> // getrusage, RUSAGE_SELF

// With CHUNK_MODULES=ON (SHRINK_ARRAY_IMPORT) it imports the module.
#ifdef SHRINK_ARRAY_IMPORT
import std;          // std::chrono, std::mt19937, std::shuffle, std::println, std::vector, ...
import shrink_array; // zero::Array, Runtime, max_threads, chunk_config::stats
#else
    #include <chrono>      // std::chrono::steady_clock
    #include <cmath>       // std::cos, std::sin, std::sqrt
    #include <exception>   // std::exception (main's catch)
    #include <ctime>       // std::time
    #include <random>      // std::mt19937, std::uniform_int_distribution, std::default_random_engine
    #include <array>       // std::array
    #include <print>       // std::println, std::print
    #include <algorithm>   // For std::shuffle
    #include <string>      // std::string, std::to_string
    #include <type_traits> // std::is_same_v (simd on the std::vector loops)
    #include <vector>      // std::vector

    #include "chunk/runtime.h"    // Runtime, Runtime::shutdown
    #include "chunk/zero_array.h" // zero::Array
    #include "chunk/threads.h"    // shrink_array::max_threads
    #include "chunk/config.h"     // chunk_config::stats, build_config::needs_explicit_phases
    #include "chunk/phases.h"     // begin_parallel_phase, finalize_parallel_phase (without OMPT)
#endif

#include "example_utils.h" // initialize_rng, report_memory_mib

using namespace shrink_array;

constexpr int iter_max = 10000;

template <typename V>
void init(int                              start0,
          int                              end0,
          int                              iter,
          const std::array<int, iter_max>& array_threshold1,
          const std::array<int, iter_max>& array_threshold2,
          V&                               arr1,
          V&                               arr2,
          V&                               arr3)
{
#pragma omp for schedule(static) nowait
    for (int i = start0; i < end0; ++i)
    {
        arr1[i] = std::sqrt(double(i));
        if (i > array_threshold1[iter])
        {
            arr2[i] = std::cos(double(2 * i));
        }
        if (i > array_threshold2[iter])
        {
            arr3[i] = std::sin(arr1[i] + arr2[i]);
        }
    }
}

template <typename V>
void calculate(double                  val,
               int                     start0,
               int                     end0,
               const std::vector<int>& index,
               std::vector<double>&    array_vec,
               const V&                arr1,
               const V&                arr2,
               const V&                arr3)
{
    const auto body = [&](int i)
    {
        const int pos = index[i - start0];
        array_vec[pos] += arr1[pos] + (arr2[pos] * arr3[i]) - arr2[i] + val;
    };
    // simd for a std::vector only: the chunk proxies do not vectorise, and asking
    // for it anyway draws -Wpass-failed. Two loops, not `if (simd : false)`:
    // icpx 2026.2 keeps the vectorisation request despite the constant-false
    // clause (clang 23 honours it).
    if constexpr (std::is_same_v<V, std::vector<double>>)
    {
#pragma omp for simd schedule(static) nowait
        for (int i = start0; i < end0; ++i)
        {
            body(i);
        }
    }
    else
    {
#pragma omp for schedule(static) nowait
        for (int i = start0; i < end0; ++i)
        {
            body(i);
        }
    }
}

template <typename V>
void calculate1(double                     val,
                int                        start0,
                int                        end0,
                const std::vector<int>&    index,
                const std::vector<double>& array_vec,
                V&                         arr1,
                const V&                   arr2,
                const V&                   arr3)
{
    const auto body = [&](int i)
    {
        const int pos = index[i - start0];
        arr1[pos] += array_vec[pos] + (arr2[pos] * arr3[i]) - arr2[i] + val;
    };
    // As in calculate: two loops, simd on the std::vector one only.
    if constexpr (std::is_same_v<V, std::vector<double>>)
    {
#pragma omp for simd schedule(static) nowait
        for (int i = start0; i < end0; ++i)
        {
            body(i);
        }
    }
    else
    {
#pragma omp for schedule(static) nowait
        for (int i = start0; i < end0; ++i)
        {
            body(i);
        }
    }
}

int main()
try
{
    // Once, before the first array. The library checks its compiled chunk size
    // itself.
    Runtime::init(true);

    constexpr int sz = 100000000;

    constexpr int freq_compress = iter_max / 10;

    constexpr int freq_reset = iter_max / 50;
    constexpr int interval   = 20000;

    const int max_thr = shrink_array::max_threads();

    std::println("Number of threads : {}", max_thr);

    auto start = std::chrono::steady_clock::now();

    std::println("Initialisation ...");
    std::println("Creation of arrays ...");

    zero::Array<double> array_chunk1(sz);
    zero::Array<double> array_chunk2(sz);
    zero::Array<double> array_chunk3(sz);

    std::vector<double> arr1(sz);
    std::vector<double> arr2(sz);
    std::vector<double> arr3(sz);
    std::vector<double> array_vec(sz);

    std::vector<int> index;

    auto                          end             = std::chrono::steady_clock::now();
    std::chrono::duration<double> elapsed_seconds = end - start;
    start                                         = end;
    std::println("\nElapsed time creation : {:g}s", elapsed_seconds.count());

#pragma omp parallel for default(shared)
    for (int i = 0; i < sz; ++i)
    {
        arr1[i] = arr2[i] = arr3[i] = 0;
        array_vec[i]                = 0;
    }

    end             = std::chrono::steady_clock::now();
    elapsed_seconds = end - start;
    start           = end;
    std::println("\nElapsed time Initialisation to zero: {:g}s", elapsed_seconds.count());

    const int min = 1;
    const int max = sz;

    // Initialize the random number generator
    const std::string str            = std::to_string(iter_max);
    const std::string seed_file_name = "seed" + str + ".txt"; // File to store the seed
    std::mt19937      rng;                                    // Random number generator
    example_utils::initialize_rng(rng, seed_file_name);

    // Create a uniform distribution for interval sizes
    std::uniform_int_distribution size_distribution(1, interval);

    // Create a uniform distribution for the starting points of the intervals
    std::uniform_int_distribution start_distribution(min, max);

    std::println("Iteration ...");

    std::array<int, iter_max> array_size{};
    std::array<int, iter_max> array_start{};
    std::array<int, iter_max> array_threshold1{};
    std::array<int, iter_max> array_threshold2{};

    for (int k = 0; k < iter_max; ++k)
    {
        const int size   = size_distribution(rng);
        const int start0 = start_distribution(rng);
        const int end0   = start0 + size;
        array_size[k]    = size;
        array_start[k]   = start0;

        std::uniform_int_distribution uni1(start0, end0);
        array_threshold1[k] = uni1(rng);
        array_threshold2[k] = uni1(rng);
    }

    end             = std::chrono::steady_clock::now();
    elapsed_seconds = end - start;
    start           = end;
    std::println("\nElapsed time distribution : {:g}s", elapsed_seconds.count());

    const int progress_interval = iter_max / 10;

    for (int k = 0; k < iter_max; ++k)
    {
        const int size   = array_size[k];
        const int start0 = array_start[k];

        int end0 = start0 + size;

        end0 = std::min(end0, sz);

        const int nsz = end0 - start0;

        // The random generator, seeded with the current time (std::mt19937, not
        // std::rand: a generator of its own, not the C library's shared state).
        std::mt19937 gen(static_cast<std::mt19937::result_type>(std::time(nullptr)));

        // The indirection: the cells of the interval in order, then shuffled
        // by windows below.
        index.resize(nsz);

        for (int p = 0; p < nsz; ++p)
        {
            index[p] = p + start0;
        }

        for (int p = 0; p < 10; ++p)
        {
            const int win_sz = std::uniform_int_distribution<int>(1, 1 + (nsz / 100))(gen);
            // A window [win_start, win_start + win_sz) strictly inside [1, nsz). Drawn
            // directly: the former rejection loop (draw win_start in [1, nsz],
            // retry while win_start + win_sz >= nsz) never terminates once nsz is
            // small -- the interval sizes go down to a few elements, and
            // one such iteration hung the run for good.
            if (nsz - win_sz - 1 < 1)
            {
                break;
            }
            const int win_start = std::uniform_int_distribution<int>(1, nsz - win_sz - 1)(gen);

            // Shuffle the vector to ensure the array is not ordered
            std::shuffle(index.begin() + win_start, index.begin() + win_start + win_sz,
                         std::default_random_engine(std::time(nullptr)));
        }

        if (k % freq_reset == 0)
        {
            std::println("Interval : [{}, {}] size : {}", start0, end0, size);

            int i = start0;

            for (; i < sz; ++i)
            {
                if (arr1[i] != 0)
                {
                    break;
                }
            }

            // Bounded: the run of non-zeros can reach the end of the arrays,
            // and the unbounded form read arr1[sz] (the libstdc++ assertion
            // of the hardened Debug build caught it, intermittently -- the
            // layout depends on the shuffle's time seed).
            while (i < sz && arr1[i] != 0)
            {
                arr1[i] = arr2[i] = arr3[i] = 0;
                array_chunk1[i] = array_chunk2[i] = array_chunk3[i] = 0;
                i++;
            }
        }
        else
        {
#pragma omp parallel
            {
                // The chunk arrays are written in this region: without an OMPT runtime
                // (libgomp) the phase is the application's to mark (chunk/phases.h).
                if constexpr (build_config::needs_explicit_phases)
                {
                    begin_parallel_phase();
                }
                // To simulate behavior of a code where we read more than we write

                init(start0, end0, k, array_threshold1, array_threshold2, arr1, arr2, arr3);
                init(start0, end0, k, array_threshold1, array_threshold2, array_chunk1, array_chunk2, array_chunk3);
                // The calculations read arr2[index[i]], an element another thread
                // initialised: every init done first. After it, each element is
                // touched by one thread only: index is a permutation of
                // [start0, end0), and every loop shares that interval out the same
                // way (schedule(static), same bounds), so calculate and calculate1,
                // nowait, meet on no element.
#pragma omp barrier

                for (int p = 0; p < 5; ++p)
                {
                    const auto val1 = static_cast<double>(p);
                    calculate(val1, start0, end0, index, array_vec, arr1, arr2, arr3);
                    const auto val2 = static_cast<double>(2 * p);
                    calculate(val2, start0, end0, index, array_vec, array_chunk1, array_chunk2, array_chunk3);

                    calculate1(val1, start0, end0, index, array_vec, arr1, arr2, arr3);
                    calculate1(val2, start0, end0, index, array_vec, array_chunk1, array_chunk2, array_chunk3);
                }
            }
            if constexpr (build_config::needs_explicit_phases)
            {
                finalize_parallel_phase();
            }
        }
        const double progress = (static_cast<double>(k) / iter_max) * 100;

        // Print the progress every 10%
        if (k % progress_interval == 0)
        {
            std::println("Progression : {:.2f}%", progress);
        }

        if (k % freq_compress == 0)
        {
            std::println("Compression");

            array_chunk1.compress();
            array_chunk2.compress();
            array_chunk3.compress();
        }
    }

    end             = std::chrono::steady_clock::now();
    elapsed_seconds = end - start;
    // {:.2f} for these three: the "Progression" line, printed at k == 0,
    // always left std::fixed / setprecision(2) on std::cout before them.
    std::println("\nElapsed time computation : {:.2f}s", elapsed_seconds.count());

    std::println("{:.2f}", static_cast<double>(arr2[2]));

    const auto lbd = [](const zero::Array<double>& arr)
    {
        const double sz0 = arr.stats();
        std::println("Chunk filling rate : {:.2f}%", sz0);
    };

    lbd(array_chunk1);
    lbd(array_chunk2);
    lbd(array_chunk3);

    if constexpr (chunk_config::stats)
    {
        Runtime::chunk_stats();
    }

    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
    {
        const long rss = usage.ru_maxrss; // Resident Set Size in kilobytes
        std::println("\nMemory consumption : {:.2f} Mo \n",
                     example_utils::report_memory_mib(static_cast<double>(rss * 1024)));
    }
    else
    {
        std::println(stderr, "Unable to retrieve information from memory.");
    }

    arr1.clear();
    arr2.clear();
    arr3.clear();

    Runtime::shutdown();

    return 0;
}
catch (const std::exception& e)
{
    // A failed allocation or std::format: said, not std::terminate().
    std::fprintf(stderr, "vectorisation_demo: %s\n", e.what());
    return 2;
}