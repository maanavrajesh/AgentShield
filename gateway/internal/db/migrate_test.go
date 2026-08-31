package db

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestSplitStatements(t *testing.T) {
	cases := map[string]struct {
		sql      string
		expected []string
	}{
		"single statement":       {"SELECT 1", []string{"SELECT 1"}},
		"trailing semicolon":     {"SELECT 1;", []string{"SELECT 1"}},
		"multiple statements":    {"SELECT 1;\nSELECT 2;\n", []string{"SELECT 1", "SELECT 2"}},
		"blank chunks are drops": {";;\n  \n;SELECT 1;", []string{"SELECT 1"}},
		"empty input":            {"", nil},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			require.Equal(t, testCase.expected, nilIfEmpty(splitStatements(testCase.sql)))
		})
	}
}

// TestMigrationsSurviveNaiveSemicolonSplitting pins the constraint the runner
// imposes: splitStatements cuts on every semicolon, so a semicolon inside a
// string literal or a function body would produce fragments that fail to
// execute. Each fragment must therefore have balanced quotes and no dollar
// quoting.
func TestMigrationsSurviveNaiveSemicolonSplitting(t *testing.T) {
	entries, err := os.ReadDir("../../migrations")
	require.NoError(t, err)

	checked := 0
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".sql") {
			continue
		}
		checked++

		t.Run(entry.Name(), func(t *testing.T) {
			contents, err := os.ReadFile(filepath.Join("../../migrations", entry.Name()))
			require.NoError(t, err)

			require.NotContains(t, string(contents), "$$", "dollar-quoted bodies would be split mid-body")

			for index, statement := range splitStatements(string(contents)) {
				require.Zero(t, strings.Count(statement, "'")%2,
					"statement %d in %s has an unbalanced quote, which means a semicolon was split out of a string literal:\n%s",
					index, entry.Name(), statement)
			}
		})
	}
	require.GreaterOrEqual(t, checked, 3, "expected at least three migration files")
}

func TestMigrationFilenamesSortInApplicationOrder(t *testing.T) {
	entries, err := os.ReadDir("../../migrations")
	require.NoError(t, err)

	previous := ""
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".sql") {
			continue
		}
		require.Regexp(t, `^\d{4}_[a-z0-9_]+\.sql$`, entry.Name())
		require.Greater(t, entry.Name(), previous, "migration files must sort into a stable order")
		previous = entry.Name()
	}
}

func nilIfEmpty(values []string) []string {
	if len(values) == 0 {
		return nil
	}
	return values
}
