/* Output rules (grammars) for the engine: llguidance 1.7.6 (MIT, the package the official server uses) behind a small C interface.
   All functions are safe to call from any thread as long as one NcGram is used by one thread at a time. Return 0 / a pointer when well, else -1 / NULL. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct NcTok NcTok;      /* vocabulary with the real Tekken splitting; one per process */
typedef struct NcGram NcGram;    /* rule state of one answer */
NcTok* nc_tok_open(const char* table_file, char* err, size_t err_cap);
void nc_tok_free(NcTok*);
uint32_t nc_tok_size(const NcTok*);
size_t nc_tok_encode(const NcTok*, const uint8_t* text, size_t n, uint32_t* out, size_t cap);
NcGram* nc_gram_new(const NcTok*, const char* text, size_t n, char* err, size_t err_cap);      /* Lark text, or llguidance JSON when it begins with '{' */
void nc_gram_free(NcGram*);
int nc_gram_mask(NcGram*, uint32_t* words, size_t n_words);       /* bit t set: token t allowed next */
int nc_gram_take(NcGram*, uint32_t token);
NcGram* nc_gram_copy(const NcGram*);                              /* independent state of the same answer; shares only the table of lexer states: never use both at the same time */
NcGram* nc_gram_copy_deep(const NcGram*);                         /* shares nothing */
int nc_gram_back(NcGram*, size_t n);                              /* only for tests: after going back, llguidance before 1.10.1 can return the mask of the branch that was given up (issue 389) */
int nc_gram_fits(NcGram*, const uint32_t* tokens, size_t n);      /* how many of them the rule would take, state unchanged */
int nc_gram_accepting(NcGram*);
int nc_gram_stopped(const NcGram*);
size_t nc_gram_error(const NcGram*, char* err, size_t err_cap);   /* length of the message, 0: none */
#ifdef __cplusplus
}
#endif
