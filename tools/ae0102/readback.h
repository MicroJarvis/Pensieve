#pragma once
#include <stdexcept>
#include <string>
#include <vector>

// The backend retains the first failure until last_error() drains it. A zero
// buffer is valid data, including after a successful read of a packed block.
static void check_backend(const std::string& field) {
    if (const char* error = backend::last_error())
        throw std::runtime_error(field + ": " + error);
}

template <class T>
static std::vector<T> download(const std::string& field, const T* ptr, size_t count) {
    if (!ptr || !count) throw std::runtime_error(field + ": missing device storage");
    std::vector<T> data(count);
    backend::memcpy_sync(data.data(), ptr, count * sizeof(T), backend::MemcpyKind::DeviceToHost);
    check_backend(field);
    return data;
}

static void check_before_seal() {
    check_backend("S1.before_seal");
}
