export interface SpeakerTurn {
  speaker: string;
  start: number;
  end: number;
  text: string;
}

export interface ChunkResult {
  id: number;
  episode_id: string;
  episode_title: string | null;
  chunk_index: number;
  speaker_name: string;
  text_content: string;
  start_time: number;
  end_time: number;
  youtube_timestamp_url: string | null;
  token_count: number;
  similarity: number;
  turns?: SpeakerTurn[] | null;
}

export interface EpisodeSummary {
  episode_id: string;
  title: string | null;
  youtube_url: string;
  duration_seconds: number | null;
  chunk_count: number;
}

export interface SpeakerSummary {
  speaker_name: string;
  chunk_count: number;
  episode_count: number;
}

export interface CorrectionRecord {
  id: number;
  chunk_id: number;
  episode_id: string;
  episode_title: string | null;
  start_time: number;
  youtube_timestamp_url: string | null;
  text_content: string;
  current_speaker: string;
  suggested_speaker: string;
  reason: string | null;
  status: string;
  created_at: string;
}

export interface DailyQueryStat {
  day: string;
  total_queries: number;
  rag_queries: number;
  search_queries: number;
  unique_users: number;
  error_count: number;
  avg_latency_ms: number;
}

export interface QueryLogEntry {
  id: number;
  mode: string;
  query_text: string;
  speaker_filter: string | null;
  episode_filter: string | null;
  result_count: number;
  latency_ms: number;
  ttft_ms: number | null;
  status_code: number;
  error_message: string | null;
  user_id: string | null;
  user_name: string | null;
  user_email: string | null;
  user_role: string | null;
  user_banned: boolean;
  client_ip: string | null;
  client_country: string | null;
  user_agent: string | null;
  created_at: string;
}

export interface AdminUserProfile {
  id: string;
  name: string | null;
  email: string | null;
  role: string;
  banned: boolean;
  ban_reason: string | null;
  created_at: string | null;
  total_queries: number;
  queries_last_24h: number;
  last_query_at: string | null;
  last_ip: string | null;
  last_country: string | null;
}

export interface AnalyticsResponse {
  days: number;
  queries_today: number;
  unique_users_today: number;
  total_queries_window: number;
  rag_queries_window: number;
  search_queries_window: number;
  error_count_window: number;
  avg_latency_ms_window: number;
  avg_ttft_ms_window: number | null;
  daily: DailyQueryStat[];
  recent_queries: QueryLogEntry[];
  recent_errors: QueryLogEntry[];
}
