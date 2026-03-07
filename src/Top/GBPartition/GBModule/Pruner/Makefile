

LOGFILE = build.log
CFLAGS = -DHLS_ALGORITHMICC
HLS_SCRIPTS ?= $(REPO_TOP)/scripts/hls/
USER_FLAGS = -I$(REPO_TOP)/src/Top/PEPartition/PEModule/PECore/Datapath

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
