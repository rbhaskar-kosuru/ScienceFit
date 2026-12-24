// Shapes of the FastAPI /ask response (docs/api.md). Optional fields may be missing.

export type Chunk = {
  index: number;
  section?: string;
  secondhand?: boolean;
};

export type Source = {
  paper_id: string;
  title?: string;
  first_author?: string;
  authors?: string[];
  year?: number;
  journal?: string;
  doi?: string;
  design?: string;
  text_source?: string;
  cited: boolean;
  relevance?: number;
  evidence?: string;
  secondhand_passage?: boolean;
  chunks?: Chunk[];
};

// answer: a cited answer; small_talk: a short reply with no sources; the rest are refusals (refused: true).
export type ReplyType = "answer" | "small_talk" | "no_evidence" | "off_topic" | "unsafe";

export type AskResponse = {
  answer: string;
  refused: boolean;
  sources: Source[];
  unverified_citations: string[];
  no_citations: boolean;
  reply_type?: ReplyType;
};

// Chat state: a list of chats with one active, so a sidebar of past chats can be added later.

export type UserMessage = { id: string; role: "user"; text: string };

export type BotMessage =
  | { id: string; role: "bot"; status: "pending" }
  | { id: string; role: "bot"; status: "answer"; data: AskResponse }
  | { id: string; role: "bot"; status: "error"; text: string };

export type Message = UserMessage | BotMessage;

export type Chat = {
  id: string;
  title: string;
  messages: Message[];
};
