CC      := gcc
CXX     := g++
CFLAGS  := -O3 -march=native -Wall -Wextra -std=c11 -fPIC -D_POSIX_C_SOURCE=200809L
CXXFLAGS := -O3 -march=native -Wall -Wextra -std=c++20 -fPIC
LDFLAGS := -shared -lm

.PHONY: all clean bench

all: libtans_codec.so libshannon_fast_codec.so libdense_w2_zskip.so libk1repack.so bench_tans

libtans_codec.so: tans_codec.c tans_codec.h nc16_format.h
	$(CC) $(CFLAGS) tans_codec.c $(LDFLAGS) -o $@

libdense_w2_zskip.so: dense_w2_zskip_codec.c dense_w2_zskip_codec.h tans_codec.c tans_codec.h nc16_format.h
	$(CC) $(CFLAGS) dense_w2_zskip_codec.c tans_codec.c $(LDFLAGS) -o $@

libk1repack.so: ../runtime/k1_repack.cc ../runtime/k1_repack.h nc16_format.h
	$(CXX) $(CXXFLAGS) -I ../include -I . -I ../runtime ../runtime/k1_repack.cc -shared -lpthread -o $@

libshannon_fast_codec.so: shannon_fast_codec.c shannon_fast_codec.h
	$(CC) $(CFLAGS) shannon_fast_codec.c $(LDFLAGS) -o $@

bench_tans: bench_tans.c tans_codec.c tans_codec.h nc16_format.h
	$(CC) $(CFLAGS) bench_tans.c tans_codec.c -lm -lpthread -o $@

clean:
	rm -f libtans_codec.so libshannon_fast_codec.so libdense_w2_zskip.so libk1repack.so bench_tans
