#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rhs.h"

static int read_integer(char **cursor, long *value) {
    char *end;
    errno = 0;
    *value = strtol(*cursor, &end, 10);
    if (end == *cursor || errno == ERANGE) {
        return 0;
    }
    *cursor = end;
    return 1;
}

static int whitespace_only(const char *line) {
    return line[strspn(line, " \t\r\n\v\f")] == '\0';
}

int load_rhs(const char *path, int n, double *b) {
    FILE *file = fopen(path, "r");
    if (!file) {
        perror(path);
        return -1;
    }

    char *line = NULL;
    size_t capacity = 0;
    int status = -1;
    const char header[] = "%%MatrixMarket matrix array integer general";
    const size_t header_size = sizeof(header) - 1;
    if (getline(&line, &capacity, file) < 0 ||
        strncmp(line, header, header_size) != 0 || !whitespace_only(line + header_size)) {
        fprintf(stderr, "Erro em '%s': esperado o cabeçalho '%s'.\n", path, header);
        goto done;
    }

    ssize_t length;
    do {
        length = getline(&line, &capacity, file);
    } while (length >= 0 && (line[0] == '%' || whitespace_only(line)));

    char *cursor = line;
    long rows, cols;
    if (length < 0 || !read_integer(&cursor, &rows) || !isspace((unsigned char)*cursor) ||
        !read_integer(&cursor, &cols) || !whitespace_only(cursor) || rows != n || cols != 1) {
        fprintf(stderr, "Erro em '%s': esperado um vetor com dimensão %d x 1.\n", path, n);
        goto done;
    }

    for (int i = 0; i < n; i++) {
        if (getline(&line, &capacity, file) < 0) {
            fprintf(stderr, "Erro em '%s': o arquivo não contém todos os %d valores.\n", path, n);
            goto done;
        }
        cursor = line;
        long value;
        if (!read_integer(&cursor, &value) || !whitespace_only(cursor) || value < -100 || value > 100) {
            fprintf(stderr, "Erro em '%s': b[%d] deve ser um inteiro entre -100 e 100.\n", path, i + 1);
            goto done;
        }
        b[i] = (double)value;
    }

    while (getline(&line, &capacity, file) >= 0) {
        if (!whitespace_only(line)) {
            fprintf(stderr, "Erro em '%s': o arquivo contém mais de %d valores.\n", path, n);
            goto done;
        }
    }
    if (!feof(file) || ferror(file)) {
        fprintf(stderr, "Erro ao terminar a leitura de '%s'.\n", path);
        goto done;
    }
    status = 0;

done:
    free(line);
    fclose(file);
    return status;
}
