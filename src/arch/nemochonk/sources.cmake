xenithium_arch_sources(
  HOST arch.cpp checkpoint.cpp placement.cpp host.cpp
  DEVICE model.cpp layer.cpp gdp.cpp attention.cpp experts.cpp mtp_experts.cpp
  SERVE serve.cpp)
set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/host.cpp PROPERTIES COMPILE_OPTIONS "-march=native;-fiopenmp")
