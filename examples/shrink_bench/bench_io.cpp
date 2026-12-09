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

#include "bench_io.h" // the declarations defined here

// The reference files' codecs. zstd (BENCH_ZSTD, set by CMake when it finds
// libzstd) writes them: about 150 times faster than bzip2 at the same size on
// these mostly-zero arrays. bzip2 (BZIP2, on by default) writes them without
// zstd, and reads back a .bz2 written before. The codec follows the file's
// extension, so an oracle of either kind is read by either build that links it.

#include <cstddef>  // std::size_t
#include <cstdio>   // stdout, stderr, std::fflush
#include <cstdlib>  // std::abort
#include <cstring>  // std::memcpy
#include <fstream>  // std::ifstream, std::ofstream
#include <iterator> // std::istreambuf_iterator
#include <print>    // std::println
#include <string>   // std::string
#include <vector>   // std::vector

#ifdef BZIP2
    #include <bzlib.h> // BZ2_bzBuffToBuffCompress, BZ2_bzBuffToBuffDecompress
#endif
#ifdef BENCH_ZSTD
    #include <zstd.h> // ZSTD_compress, ZSTD_decompress, ZSTD_getFrameContentSize
#endif

namespace
{
std::vector<char> read_whole_file(const std::string& name)
{
    std::ifstream in_file(name, std::ios_base::binary);
    if (!in_file)
    {
        std::println(stderr, "Error opening {} to (de)compress it", name);
        std::abort();
    }
    return {std::istreambuf_iterator<char>(in_file), std::istreambuf_iterator<char>()};
}

void write_whole_file(const std::string& name, const char* data, std::size_t size)
{
    std::ofstream out_file(name, std::ios_base::binary);
    if (!out_file || !out_file.write(data, static_cast<std::streamsize>(size)))
    {
        std::println(stderr, "Error writing {}", name);
        std::abort();
    }
}

#ifdef BENCH_ZSTD
/// zstd level: 3, its default. On a 120 MB oracle file 0.07 s against bzip2 -9's
/// 10 s, 0.05 MB either way; higher levels gain little on runs of equal values.
constexpr int zstd_level = 3;

void zstd_compress(const std::string& source_file, const std::string& dest_file)
{
    const std::vector<char> in = read_whole_file(source_file);
    std::vector<char>       out(ZSTD_compressBound(in.size()));
    const std::size_t       n = ZSTD_compress(out.data(), out.size(), in.data(), in.size(), zstd_level);
    if (ZSTD_isError(n) != 0U)
    {
        std::println(stderr, "zstd compression of {} failed: {}", source_file, ZSTD_getErrorName(n));
        std::abort();
    }
    write_whole_file(dest_file, out.data(), n);
}

void zstd_decompress(const std::string& source_file, const std::string& dest_file)
{
    const std::vector<char>  in   = read_whole_file(source_file);
    const unsigned long long size = ZSTD_getFrameContentSize(in.data(), in.size());
    if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN)
    {
        std::println(stderr, "{} is not a zstd frame with its size (as zstd_compress writes)", source_file);
        std::abort();
    }
    std::vector<char> out(size);
    const std::size_t n = ZSTD_decompress(out.data(), out.size(), in.data(), in.size());
    if (ZSTD_isError(n) != 0U || n != size)
    {
        std::println(stderr, "zstd decompression of {} failed: {}", source_file,
                     ZSTD_isError(n) != 0U ? ZSTD_getErrorName(n) : "size mismatch");
        std::abort();
    }
    write_whole_file(dest_file, out.data(), n);
}
#endif // BENCH_ZSTD

#ifdef BZIP2
// The bench's own bzip2 layout: the original length (unsigned int), then one
// BZ2_bzBuffToBuffCompress block.
void bzip2_compress(const std::string& source_file, const std::string& dest_file)
{
    std::vector<char>  buffer     = read_whole_file(source_file);
    const unsigned int source_len = buffer.size();

    auto dest_len = static_cast<unsigned int>((source_len * 1.01) + 600); // Estimate of the compressed size
    std::vector<char> dest_buffer(dest_len);

    const Int result = BZ2_bzBuffToBuffCompress(dest_buffer.data(), &dest_len, buffer.data(), source_len, 9, 0, 30);
    if (result != BZ_OK)
    {
        // Abort, not return: write_binary_file() unlinks the .bin next, which
        // would leave the oracle without this file.
        std::println(stderr, "bzip2 compression of {} failed: {}", source_file, result);
        std::abort();
    }

    std::ofstream out_file(dest_file, std::ios_base::binary);
    out_file.write(reinterpret_cast<const char*>(&source_len), sizeof(source_len));
    out_file.write(dest_buffer.data(), dest_len);
    if (!out_file)
    {
        std::println(stderr, "Error writing {}", dest_file);
        std::abort();
    }
}

void bzip2_decompress(const std::string& source_file, const std::string& dest_file)
{
    std::vector<char> source_buffer = read_whole_file(source_file);
    unsigned int      original_len  = 0;
    if (source_buffer.size() < sizeof(original_len))
    {
        std::println(stderr, "Error reading compressed data size.");
        std::abort();
    }
    std::memcpy(&original_len, source_buffer.data(), sizeof(original_len)); // Read the original size
    const unsigned int source_len = source_buffer.size() - sizeof(original_len);
    char*              source     = source_buffer.data() + sizeof(original_len);
    unsigned int       dest_len   = original_len; // Initialize the size of the output buffer

    std::vector<char> dest_buffer(dest_len);

    Int result = BZ2_bzBuffToBuffDecompress(dest_buffer.data(), &dest_len, source, source_len, 0, 0);

    while (result == BZ_OUTBUFF_FULL)
    {
        dest_len *= 2; // Dynamically increase the size of the output buffer
        dest_buffer.resize(dest_len);
        result = BZ2_bzBuffToBuffDecompress(dest_buffer.data(), &dest_len, source, source_len, 0, 0);
    }

    if (result != BZ_OK)
    {
        std::println(stderr, "bzip2 decompression of {} failed: {}", source_file, result);
        std::abort();
    }
    write_whole_file(dest_file, dest_buffer.data(), dest_len);
}
#endif // BZIP2

bool is_zst(const std::string& name)
{
    return name.ends_with(compressed_zstd_suffix);
}

/// @brief Abort: @p file needs a codec this build has not (libzstd / bzip2).
/// @details Each branch of compress_file() / decompress_file() calls it in the
///          #else of its own codec, so that no build has code after a branch
///          that every codec ends with a return (Coverity: structurally dead code).
[[noreturn]] [[maybe_unused]] void no_codec(const char* what, const std::string& file)
{
    std::println(stderr, "{} {}: this build has not its codec (libzstd / bzip2)", what, file);
    std::abort();
}
} // namespace

void compress_file(const std::string& source_file, const std::string& dest_file)
{
    if (is_zst(dest_file))
    {
#ifdef BENCH_ZSTD
        zstd_compress(source_file, dest_file);
#else
        no_codec("Cannot write", dest_file);
#endif
    }
    else
    {
#ifdef BZIP2
        bzip2_compress(source_file, dest_file);
#else
        no_codec("Cannot write", dest_file);
#endif
    }
}

void decompress_file(const std::string& source_file, const std::string& dest_file)
{
    if (is_zst(source_file))
    {
#ifdef BENCH_ZSTD
        zstd_decompress(source_file, dest_file);
#else
        no_codec("Cannot read", source_file);
#endif
    }
    else
    {
#ifdef BZIP2
        bzip2_decompress(source_file, dest_file);
#else
        no_codec("Cannot read", source_file);
#endif
    }
    std::println("Successful decompression : {} -> {}", source_file, dest_file);
    std::fflush(stdout);
}
