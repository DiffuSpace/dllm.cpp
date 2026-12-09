# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# examples

if (NOT EMSCRIPTEN)
    add_subdirectory(speculative-self)
endif()
