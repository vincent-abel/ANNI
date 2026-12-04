/*
** Encode a UTF-8 file with a BPE vocab → packed int32 LE ids.
** Usage: pretok_ids VOCAB.txt TEXT.txt OUT.bin [max_bytes]
**
** A 0x1E byte (DOC_SEP in scripts/fetch_mix.py) ends a document: the text
** on each side is encoded apart and the byte becomes VOCAB_EOS. A file
** without it is encoded as one text, as before.
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bpe.h"
#include "vocab.h"

#define DOC_SEP	0x1E

int main(int argc, char **argv)
{
	bpe *tok;
	FILE *fp;
	long sz;
	long cap;
	char *buf;
	int *ids;
	int n;
	int k;
	long docs;
	char *p;
	char *end;
	char *sep;
	size_t wrote;

	if (argc < 4) {
		fprintf(stderr, "usage: %s VOCAB TEXT OUT [max_bytes]\n", argv[0]);
		return 2;
	}
	tok = bpe_load(argv[1]);
	if (!tok) {
		fprintf(stderr, "bpe_load failed: %s\n", argv[1]);
		return 1;
	}
	fp = fopen(argv[2], "rb");
	if (!fp) {
		perror(argv[2]);
		bpe_free(&tok);
		return 1;
	}
	fseek(fp, 0, SEEK_END);
	sz = ftell(fp);
	rewind(fp);
	cap = sz;
	if (argc >= 5 && atol(argv[4]) > 0 && atol(argv[4]) < sz)
		cap = atol(argv[4]);
	buf = malloc((size_t)cap + 1);
	ids = malloc((size_t)cap * sizeof(int));
	if (!buf || !ids) {
		free(buf);
		free(ids);
		fclose(fp);
		bpe_free(&tok);
		return 1;
	}
	if (fread(buf, 1, (size_t)cap, fp) != (size_t)cap) {
		fclose(fp);
		free(buf);
		free(ids);
		bpe_free(&tok);
		return 1;
	}
	fclose(fp);
	buf[cap] = '\0';
	/* Every id covers at least one byte and every separator one EOS, so cap ids fit. */
	n = 0;
	docs = 0;
	p = buf;
	end = buf + cap;
	while (p < end) {
		sep = memchr(p, DOC_SEP, (size_t)(end - p));
		if (!sep)
			sep = end;
		if (sep > p) {
			k = bpe_encode_n(tok, p, (size_t)(sep - p), ids + n, (int)(cap - n));
			if (k < 0) {
				fprintf(stderr, "encode failed at byte %ld\n", (long)(p - buf));
				free(buf);
				free(ids);
				bpe_free(&tok);
				return 1;
			}
			n += k;
		}
		if (sep < end) {
			ids[n++] = VOCAB_EOS;
			docs++;
		}
		p = sep + 1;
	}
	free(buf);
	bpe_free(&tok);
	if (n < 2) {
		free(ids);
		fprintf(stderr, "encode produced %d ids\n", n);
		return 1;
	}
	fp = fopen(argv[3], "wb");
	if (!fp) {
		perror(argv[3]);
		free(ids);
		return 1;
	}
	wrote = fwrite(ids, sizeof(int), (size_t)n, fp);
	fclose(fp);
	free(ids);
	if (wrote != (size_t)n) {
		fprintf(stderr, "short write\n");
		return 1;
	}
	fprintf(stderr, "wrote %d ids, %ld documents -> %s\n", n, docs, argv[3]);
	return 0;
}
