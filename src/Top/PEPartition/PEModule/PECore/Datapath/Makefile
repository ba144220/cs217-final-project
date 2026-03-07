

# Copyright (c) 2016-2019, NVIDIA CORPORATION.  All rights reserved.
# 
# Licensed under the Apache License, Version 2.0 (the "License")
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
#

LOGFILE = build.log
CFLAGS = -DHLS_ALGORITHMICC
HLS_SCRIPTS ?= $(REPO_TOP)/scripts/hls/

include $(HLS_SCRIPTS)/Makefile_src

SPARSE_M_VALUES ?= 4 8

all: $(foreach m,$(SPARSE_M_VALUES),run_m$(m))

sim_test_m%: $(wildcard *.h) $(wildcard *.cpp)
	$(CC) -o $@ $(CFLAGS) -DSPARSE_M_OVERRIDE=$* $(USER_FLAGS) $(wildcard *.cpp) $(BOOSTLIBS) $(LIBS) > build_m$*.log 2>&1

run_m%: sim_test_m%
	@echo "====== Running M=$* ======"
	./$<

run: run_m4

sim_test: sim_test_m4

clean_local:
	rm -f sim_test_m* build_m*.log
