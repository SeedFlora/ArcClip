import type { Dashboard, Job, ProjectDetail, SystemInfo } from "./types";

export async function request<T>(
  path: string,
  options?: RequestInit,
): Promise<T> {
  const response = await fetch(path, {
    ...options,
    headers: {
      ...(options?.method &&
      !["GET", "HEAD"].includes(options.method.toUpperCase())
        ? { "Content-Type": "application/json" }
        : {}),
      ...options?.headers,
    },
  });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const value = await response.json();
      message =
        typeof value.detail === "string"
          ? value.detail
          : JSON.stringify(value.detail ?? value.error ?? value);
    } catch {
      /* A server can return a non-JSON error page. */
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const api = {
  dashboard: () => request<Dashboard>("/api/dashboard"),
  project: (id: string) =>
    request<ProjectDetail>(`/api/projects/${encodeURIComponent(id)}`),
  system: () => request<SystemInfo>("/api/system"),
  job: (
    action: string,
    project_id: string | null,
    options: Record<string, unknown>,
  ) =>
    request<{ job: Job }>("/api/jobs", {
      method: "POST",
      body: JSON.stringify({
        action,
        ...(project_id ? { project_id } : {}),
        options,
      }),
    }),
  cancel: (id: string) =>
    request<{ job: Job }>(`/api/jobs/${encodeURIComponent(id)}/cancel`, {
      method: "POST",
    }),
  retry: (id: string) =>
    request<{ job: Job }>(`/api/jobs/${encodeURIComponent(id)}/retry`, {
      method: "POST",
    }),
  editorial: (project: string, clip: string, value: Record<string, unknown>) =>
    request<{ project: ProjectDetail }>(
      `/api/projects/${encodeURIComponent(project)}/clips/${encodeURIComponent(clip)}/editorial`,
      { method: "PUT", body: JSON.stringify(value) },
    ),
  review: (project: string, clip: string, value: Record<string, unknown>) =>
    request<{ project: ProjectDetail }>(
      `/api/projects/${encodeURIComponent(project)}/clips/${encodeURIComponent(clip)}/review`,
      { method: "PUT", body: JSON.stringify(value) },
    ),
};
