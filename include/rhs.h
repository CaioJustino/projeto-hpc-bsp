#ifndef RHS_H
#define RHS_H

/* Lê um vetor Matrix Market inteiro com n linhas e uma coluna para b.
   Retorna 0 em caso de sucesso ou -1 em caso de erro. */
int load_rhs(const char *path, int n, double *b);

#endif
