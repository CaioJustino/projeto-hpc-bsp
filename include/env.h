#ifndef ENV_H
#define ENV_H

typedef enum {
    ENV_SELECTION_VALID,
    ENV_SELECTION_INVALID
} EnvSelectionStatus;

/* Lê METHOD e resolve MATRIX para os caminhos da matriz e do vetor b. */
EnvSelectionStatus read_env_selection(int *method_id, const char **matrix_path, const char **rhs_path);

#endif
