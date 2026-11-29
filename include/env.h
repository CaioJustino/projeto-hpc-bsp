#ifndef ENV_H
#define ENV_H

typedef enum {
    ENV_SELECTION_ABSENT,
    ENV_SELECTION_VALID,
    ENV_SELECTION_INVALID
} EnvSelectionStatus;

/* Lê o ID de METHOD e resolve MATRIX para um caminho relativo à raiz do projeto. */
EnvSelectionStatus read_env_selection(int *method_id, const char **matrix_path);

#endif
