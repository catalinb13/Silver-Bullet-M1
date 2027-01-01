obj-m += agx_vote_hold.o
KVER ?= $(shell uname -r)
KDIR ?= /lib/modules/$(KVER)/build
LLVM ?= 1

all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) LLVM=$(LLVM) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) LLVM=$(LLVM) clean
