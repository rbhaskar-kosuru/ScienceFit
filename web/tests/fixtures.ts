// Made-up papers for tests only: no real titles, authors or answers.
import type { Source } from "@/lib/types";

export function source(overrides: Partial<Source> & { paper_id: string }): Source {
  return { title: "A made-up study", first_author: "Test Author", cited: false, chunks: [], ...overrides };
}

export const SOURCES: Source[] = [
  source({ paper_id: "alpha_2020", cited: true }),
  source({ paper_id: "beta_2019", cited: true }),
  source({ paper_id: "gamma_2018", cited: false }),
];
