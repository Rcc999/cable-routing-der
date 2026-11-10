# Third-party libraries, all fetched at configure time (needs network the first
# time; later configures reuse the copies in the build directory).
#
#   Eigen 3.4.0     -> Eigen3::Eigen   linear algebra, sparse Cholesky
#   GLFW 3.4        -> glfw            window backend (see glfw.cmake)
#   Polyscope 2.6.1 -> polyscope       viewer (same version as the course exercises)
#   TinyAD          -> TinyAD          forward-mode autodiff for gradients and Hessians

include(FetchContent)

# --- Eigen -------------------------------------------------------------------
# Header-only. Eigen's own CMakeLists configures tests and docs we do not need,
# so download it without add_subdirectory and expose the headers ourselves.
FetchContent_Declare(
    eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    SOURCE_SUBDIR do-not-add-subdirectory
)
FetchContent_MakeAvailable(eigen)
if(NOT TARGET Eigen3::Eigen)
    add_library(Eigen3::Eigen INTERFACE IMPORTED GLOBAL)
    # SYSTEM silences warnings coming from inside Eigen headers.
    target_include_directories(Eigen3::Eigen SYSTEM INTERFACE "${eigen_SOURCE_DIR}")
endif()

# --- GLFW, then Polyscope ----------------------------------------------------
# GLFW must exist before Polyscope so Polyscope adopts it instead of its 3.3.9.
include(glfw)

FetchContent_Declare(
    polyscope
    GIT_REPOSITORY https://github.com/nmwsharp/polyscope.git
    GIT_TAG v2.6.1
    GIT_SHALLOW TRUE
    SYSTEM  # treat its headers as system headers: no warnings from them in our code
)
FetchContent_MakeAvailable(polyscope)

# --- TinyAD ------------------------------------------------------------------
# No release tags upstream, so pin a commit. Its CMakeLists reuses the
# Eigen3::Eigen target defined above.
FetchContent_Declare(
    tinyad
    GIT_REPOSITORY https://github.com/patr-schm/TinyAD.git
    GIT_TAG 4b48d1a1a588874556a692a3abbdecd0db4c23e1
    SYSTEM
)
FetchContent_MakeAvailable(tinyad)
