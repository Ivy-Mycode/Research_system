"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  Database,
  FilePenLine,
  FileUp,
  HardDriveUpload,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Trash2,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  deleteKnowledgeSource,
  fetchKnowledgeSources,
  rebuildKnowledgeIndex,
  replaceKnowledgeFile,
  uploadKnowledgeFile,
} from "@/lib/api";
import type { AuthUser, KnowledgeSource } from "@/lib/types";

type KnowledgePanelProps = {
  open: boolean;
  user: AuthUser | null;
  onClose: () => void;
};

function formatTimestamp(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("zh-CN", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function KnowledgePanel({ open, user, onClose }: KnowledgePanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const replaceInputRef = useRef<HTMLInputElement | null>(null);
  const [sources, setSources] = useState<KnowledgeSource[]>([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [reindexing, setReindexing] = useState(false);
  const [actingSourceId, setActingSourceId] = useState<string | null>(null);
  const [replaceTargetId, setReplaceTargetId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const totalChunks = useMemo(
    () => sources.reduce((sum, item) => sum + item.chunk_count, 0),
    [sources]
  );

  useEffect(() => {
    if (!open || !user) return;
    setLoading(true);
    setError(null);
    fetchKnowledgeSources()
      .then((items) => setSources(items))
      .catch((err) => setError(err instanceof Error ? err.message : "知识库加载失败"))
      .finally(() => setLoading(false));
  }, [open, user]);

  const refreshSources = async () => {
    if (!user) return;
    setLoading(true);
    setError(null);
    try {
      const items = await fetchKnowledgeSources();
      setSources(items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "知识库加载失败");
    } finally {
      setLoading(false);
    }
  };

  const handleUploadClick = () => fileInputRef.current?.click();

  const handleFileChange = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || !user) return;

    setUploading(true);
    setError(null);
    setNotice(null);
    try {
      const result = await uploadKnowledgeFile(file);
      setNotice(`已导入 ${result.filename}，生成 ${result.chunk_count} 个检索分块。`);
      await refreshSources();
    } catch (err) {
      setError(err instanceof Error ? err.message : "文件上传失败");
    } finally {
      setUploading(false);
    }
  };

  const handleReindex = async () => {
    if (!user) return;
    setReindexing(true);
    setError(null);
    setNotice(null);
    try {
      const result = await rebuildKnowledgeIndex();
      setNotice(`索引已重建，当前共 ${result.document_count} 个知识块。`);
      await refreshSources();
    } catch (err) {
      setError(err instanceof Error ? err.message : "索引重建失败");
    } finally {
      setReindexing(false);
    }
  };

  const handleReplaceClick = (sourceId: string) => {
    setReplaceTargetId(sourceId);
    replaceInputRef.current?.click();
  };

  const handleReplaceFileChange = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || !user || !replaceTargetId) return;

    setActingSourceId(replaceTargetId);
    setError(null);
    setNotice(null);
    try {
      const result = await replaceKnowledgeFile(replaceTargetId, file);
      setNotice(`已替换 ${result.filename}，source_id 保持为 ${result.source_id}。`);
      await refreshSources();
    } catch (err) {
      setError(err instanceof Error ? err.message : "文档替换失败");
    } finally {
      setActingSourceId(null);
      setReplaceTargetId(null);
    }
  };

  const handleDeleteSource = async (source: KnowledgeSource) => {
    if (!user) return;
    const confirmed = window.confirm(`确认删除文档源「${source.filename}」吗？该操作会同步删除其检索分块并重建索引。`);
    if (!confirmed) return;

    setActingSourceId(source.source_id);
    setError(null);
    setNotice(null);
    try {
      const result = await deleteKnowledgeSource(source.source_id);
      setNotice(`已删除 ${source.filename}，当前剩余 ${result.document_count} 个知识块。`);
      await refreshSources();
    } catch (err) {
      setError(err instanceof Error ? err.message : "文档删除失败");
    } finally {
      setActingSourceId(null);
    }
  };

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/55 px-4" onClick={onClose}>
      <Card
        className="flex max-h-[88vh] w-full max-w-5xl gap-0 overflow-hidden rounded-[28px] border-border/70 bg-background/95 py-0 shadow-2xl backdrop-blur"
        onClick={(event) => event.stopPropagation()}
      >
        <CardHeader className="border-b border-border/60 py-5">
          <div className="flex items-start justify-between gap-4">
            <div>
              <CardTitle className="flex items-center gap-2 text-lg">
                <Database className="h-5 w-5 text-primary" />
                知识库工作台
              </CardTitle>
              <CardDescription className="mt-1">
                上传研究资料，自动完成切分、入库与索引构建，并接入当前 RAG 检索链路。
              </CardDescription>
            </div>
            <Button variant="ghost" size="icon" className="h-8 w-8" onClick={onClose}>
              <X className="h-4 w-4" />
            </Button>
          </div>
        </CardHeader>

        <CardContent className="min-h-0 flex-1 overflow-hidden px-0">
          {!user ? (
            <div className="flex h-[420px] flex-col items-center justify-center gap-4 px-8 text-center">
              <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-amber-500/10 text-amber-600">
                <ShieldAlert className="h-8 w-8" />
              </div>
              <div>
                <p className="text-base font-semibold text-foreground">登录后可管理知识库</p>
                <p className="mt-2 max-w-md text-sm text-muted-foreground">
                  文件上传、文档源查看和索引重建都需要登录态，用于区分知识库维护操作。
                </p>
              </div>
            </div>
          ) : (
            <div className="grid h-full min-h-0 grid-cols-1 lg:grid-cols-[320px_minmax(0,1fr)]">
              <section className="border-b border-border/60 p-5 lg:border-b-0 lg:border-r">
                <div className="space-y-5">
                  <div className="rounded-2xl border border-border/60 bg-card/70 p-4">
                    <p className="text-xs font-medium uppercase tracking-[0.18em] text-muted-foreground">
                      当前概况
                    </p>
                    <div className="mt-4 grid grid-cols-2 gap-3">
                      <div className="rounded-xl bg-muted/40 p-3">
                        <p className="text-[11px] text-muted-foreground">文档源</p>
                        <p className="mt-1 text-xl font-semibold text-foreground">{sources.length}</p>
                      </div>
                      <div className="rounded-xl bg-muted/40 p-3">
                        <p className="text-[11px] text-muted-foreground">知识块</p>
                        <p className="mt-1 text-xl font-semibold text-foreground">{totalChunks}</p>
                      </div>
                    </div>
                  </div>

                  <div className="space-y-3 rounded-2xl border border-dashed border-border/70 bg-muted/25 p-4">
                    <div>
                      <p className="text-sm font-semibold text-foreground">上传文档</p>
                      <p className="mt-1 text-xs leading-5 text-muted-foreground">
                        支持 `txt / md / csv / json / jsonl / pdf`。上传后会自动切分并重建本地检索索引。
                      </p>
                    </div>
                    <input
                      ref={fileInputRef}
                      type="file"
                      className="hidden"
                      accept=".txt,.md,.markdown,.csv,.json,.jsonl,.pdf,application/pdf"
                      onChange={handleFileChange}
                    />
                    <input
                      ref={replaceInputRef}
                      type="file"
                      className="hidden"
                      accept=".txt,.md,.markdown,.csv,.json,.jsonl,.pdf,application/pdf"
                      onChange={handleReplaceFileChange}
                    />
                    <Button
                      onClick={handleUploadClick}
                      className="w-full justify-center gap-2"
                      disabled={uploading || reindexing || actingSourceId !== null}
                    >
                      {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileUp className="h-4 w-4" />}
                      {uploading ? "上传处理中..." : "上传研究资料"}
                    </Button>
                    <Button
                      variant="outline"
                      onClick={handleReindex}
                      className="w-full justify-center gap-2"
                      disabled={uploading || reindexing || actingSourceId !== null}
                    >
                      {reindexing ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}
                      {reindexing ? "重建中..." : "手动重建索引"}
                    </Button>
                  </div>

                  {(error || notice) && (
                    <div
                      className={[
                        "rounded-2xl border px-4 py-3 text-sm",
                        error
                          ? "border-rose-500/30 bg-rose-500/10 text-rose-600"
                          : "border-emerald-500/30 bg-emerald-500/10 text-emerald-700",
                      ].join(" ")}
                    >
                      {error ?? notice}
                    </div>
                  )}
                </div>
              </section>

              <section className="min-h-0 p-5">
                <div className="flex h-full min-h-0 flex-col">
                  <div className="mb-4 flex items-center justify-between gap-4">
                    <div>
                      <p className="text-sm font-semibold text-foreground">文档源管理</p>
                      <p className="mt-1 text-xs text-muted-foreground">
                        每次上传都会记录原始文件、切分数量和索引状态，便于排查 RAG 结果来源。
                      </p>
                    </div>
                    <Button variant="ghost" size="sm" onClick={refreshSources} disabled={loading}>
                      {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}
                      刷新
                    </Button>
                  </div>

                  <div className="scrollbar-elegant min-h-0 flex-1 space-y-3 overflow-y-auto pr-1">
                    {loading ? (
                      <div className="flex h-full min-h-[280px] items-center justify-center text-sm text-muted-foreground">
                        <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                        正在加载知识库文档源...
                      </div>
                    ) : sources.length === 0 ? (
                      <div className="flex h-full min-h-[280px] flex-col items-center justify-center gap-3 rounded-3xl border border-dashed border-border/60 bg-muted/20 px-6 text-center">
                        <HardDriveUpload className="h-8 w-8 text-muted-foreground" />
                        <div>
                          <p className="text-sm font-medium text-foreground">还没有导入任何资料</p>
                          <p className="mt-1 text-xs text-muted-foreground">
                            上传你的研究文档后，Hybrid Retrieval 会把它们一起纳入召回。
                          </p>
                        </div>
                      </div>
                    ) : (
                      sources.map((source) => (
                        <div
                          key={source.source_id}
                          className="rounded-3xl border border-border/60 bg-card/65 p-4 shadow-sm"
                        >
                          <div className="flex flex-wrap items-start justify-between gap-3">
                            <div className="min-w-0 flex-1">
                              <p className="truncate text-sm font-semibold text-foreground">
                                {source.filename}
                              </p>
                              <p className="mt-1 break-all text-xs text-muted-foreground">
                                {source.stored_path}
                              </p>
                            </div>
                            <Badge variant="secondary" className="rounded-full px-3 py-1">
                              {source.parser.toUpperCase()}
                            </Badge>
                          </div>

                          <div className="mt-4 grid gap-3 sm:grid-cols-3">
                            <div className="rounded-2xl bg-muted/35 p-3">
                              <p className="text-[11px] text-muted-foreground">切分块数</p>
                              <p className="mt-1 text-sm font-semibold text-foreground">
                                {source.chunk_count}
                              </p>
                            </div>
                            <div className="rounded-2xl bg-muted/35 p-3">
                              <p className="text-[11px] text-muted-foreground">文件大小</p>
                              <p className="mt-1 text-sm font-semibold text-foreground">
                                {formatBytes(source.byte_size)}
                              </p>
                            </div>
                            <div className="rounded-2xl bg-muted/35 p-3">
                              <p className="text-[11px] text-muted-foreground">上传时间</p>
                              <p className="mt-1 text-sm font-semibold text-foreground">
                                {formatTimestamp(source.uploaded_at)}
                              </p>
                            </div>
                          </div>

                          <div className="mt-4 flex flex-wrap gap-2">
                            <Badge variant="outline" className="rounded-full px-3 py-1 text-[11px]">
                              source_id: {source.source_id}
                            </Badge>
                            {"username" in source.metadata && typeof source.metadata.username === "string" ? (
                              <Badge variant="outline" className="rounded-full px-3 py-1 text-[11px]">
                                上传者: {String(source.metadata.username)}
                              </Badge>
                            ) : null}
                          </div>
                          <div className="mt-4 flex flex-wrap gap-2">
                            <Button
                              variant="outline"
                              size="sm"
                              className="gap-1.5"
                              disabled={uploading || reindexing || actingSourceId !== null}
                              onClick={() => handleReplaceClick(source.source_id)}
                            >
                              {actingSourceId === source.source_id ? (
                                <Loader2 className="h-4 w-4 animate-spin" />
                              ) : (
                                <FilePenLine className="h-4 w-4" />
                              )}
                              替换文档
                            </Button>
                            <Button
                              variant="outline"
                              size="sm"
                              className="gap-1.5 text-rose-600 hover:text-rose-700"
                              disabled={uploading || reindexing || actingSourceId !== null}
                              onClick={() => handleDeleteSource(source)}
                            >
                              {actingSourceId === source.source_id ? (
                                <Loader2 className="h-4 w-4 animate-spin" />
                              ) : (
                                <Trash2 className="h-4 w-4" />
                              )}
                              删除文档
                            </Button>
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </section>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
