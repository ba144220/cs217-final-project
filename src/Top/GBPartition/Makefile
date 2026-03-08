# Copyright (c) 2016-2019, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

LOGFILE = build.log
CFLAGS = -DHLS_ALGORITHMICC
DEBUG_FLAG = -DDEBUG_LEVEL=5
HLS_SCRIPTS ?= $(REPO_TOP)/scripts/hls/

include $(HLS_SCRIPTS)/Makefile_src

.PHONY: all run run_sparse

all: clean sim_test run sim_test_sparse run_sparse

run:
	./sim_test

sim_test: $(wildcard *.h) $(wildcard *.cpp)
	$(CC) -o sim_test $(CFLAGS) $(USER_FLAGS) $(wildcard *.cpp) $(BOOSTLIBS) $(LIBS) > $(LOGFILE) 2>&1

SPARSE_FLAGS = -DCSV_FILE=\"./axi_commands_sparse_test.csv\" -DEXPECTED_OUTPUTS=3 -DEXPECTED_STARTS=3 -DEXPECTED_DONES=3 -DVERIFY_OUTPUTS

sim_test_sparse: $(wildcard *.h) $(wildcard *.cpp)
	$(CC) -o sim_test_sparse $(CFLAGS) $(SPARSE_FLAGS) $(USER_FLAGS) $(wildcard *.cpp) $(BOOSTLIBS) $(LIBS) > $(LOGFILE) 2>&1

run_sparse: sim_test_sparse
	./sim_test_sparse

sim_test_debug: $(wildcard *.h) $(wildcard *.cpp)
	$(CC) -o sim_test $(CFLAGS) $(DEBUG_FLAG) $(USER_FLAGS) $(wildcard *.cpp) $(BOOSTLIBS) $(LIBS) > $(LOGFILE) 2>&1