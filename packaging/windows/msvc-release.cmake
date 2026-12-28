# The Rust `cmake` crate replaces CMake's own release flags for Visual Studio and loses /O2, which
# left whisper.cpp and CTranslate2 unoptimised and many times slower. Put it back for release
# code only: CMake's compiler checks run as Debug, where /O2 is an error next to /RTC1.
add_compile_options(
  "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:C,CXX>>:/O2>"
  "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:C,CXX>>:/DNDEBUG>")
