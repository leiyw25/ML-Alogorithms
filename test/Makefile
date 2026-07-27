CC = gcc
CFLAGS = -Wall -Wextra -O2 -I../model
LDFLAGS = -lm

# Source files
MODEL_SRCS = ../model/data_utils.c ../model/logistic_regression.c \
             ../model/svm.c ../model/ann.c ../model/boosting_tree.c
TEST_SRC = test_all.c

# Object files
MODEL_OBJS = $(MODEL_SRCS:.c=.o)
TEST_OBJ = $(TEST_SRC:.c=.o)

# Executable
TARGET = test_all

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(MODEL_OBJS) $(TEST_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(MODEL_OBJS) $(TEST_OBJ) $(TARGET) *.bin log/*.log

run: $(TARGET)
	./$(TARGET)

# Windows-specific targets
win:
	cl /EHsc /I../model /O2 /Fe:test_all.exe $(MODEL_SRCS) $(TEST_SRC)

win_run: win
	test_all.exe

win_clean:
	del /F /Q *.obj *.exe *.bin log\*.log