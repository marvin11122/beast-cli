CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -std=c11

all: beast

beast: src/beast.c
	$(CC) $(CFLAGS) -o $@ src/beast.c

clean:
	rm -f beast

.PHONY: all clean
