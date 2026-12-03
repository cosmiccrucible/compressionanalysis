# Runs "complens probe-library" for the post-build step. Never fails the build: a missing or
# failing engine only prints a warning (the app generates the probes on first start instead).
# Usage: cmake -DPY=<python> -DLAB=<compressor-lab> -DOUT=<dir> -DSR=<rate> -P GenerateProbes.cmake
if(NOT EXISTS "${PY}")
    message(STATUS "CompLens probes: python '${PY}' not found, skipping the probe library (generated on first start)")
    return()
endif()
set(_code "import sys;sys.path.insert(0,r'${LAB}');from complens.cli import main;sys.exit(main())")
execute_process(
    COMMAND "${PY}" -u -c "${_code}" probe-library --out "${OUT}" --sr "${SR}"
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE _err)
if(_rc EQUAL 0)
    message(STATUS "CompLens probes: library ready in ${OUT}")
else()
    message(STATUS "CompLens probes: probe-library exited ${_rc} (skipped; the app generates the probes on first start). ${_err}")
endif()
