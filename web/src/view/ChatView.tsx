import { Download, ExternalLink, FileText } from "lucide-react";
import { ChatBox } from "#root/component/ChatBox";
import DocumentRender from "#root/component/DocumentRender";
import { GenerationLogPanel } from "#root/component/GenerationLogPanel";
import { useQueryChatDetail } from "#root/query/chatDetail";
import { useAppStore } from "#root/store/useAppStore";

export const ChatView = () => {
	const { activeChatId } = useAppStore();
	const { data, isLoading } = useQueryChatDetail(
		Number(activeChatId),
		activeChatId !== null,
	);

	const isReady = !isLoading && activeChatId !== null;
	const hasExport = Boolean(data?.has_hwp || data?.has_pdf);

	return (
		<div className="flex-1 flex overflow-hidden">
			{/* Left Half: Chat */}
			<div className="w-1/2 flex flex-col border-r border-border relative">
				<div className="flex-1 overflow-y-auto p-6">
					{isReady && (
						<GenerationLogPanel
							chatId={Number(activeChatId)}
							messages={data?.messages || []}
						/>
					)}
				</div>
				<ChatBox onSubmit={() => {}} onStop={() => {}} isStreaming={false} />
			</div>

			{/* Right Half: Artifact */}
			<div className="w-1/2 flex flex-col bg-muted">
				{isReady && hasExport && (
					<div className="h-14 shrink-0 flex items-center justify-end gap-2 px-4 border-b border-border bg-background">
						{data?.has_hwp && (
							<a
								href={`/api/chats/${activeChatId}/hwp`}
								className="inline-flex items-center gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm font-medium hover:bg-muted"
							>
								<Download className="h-4 w-4" />
								HWP 다운로드
							</a>
						)}
						{data?.has_pdf && (
							<a
								href={`/api/chats/${activeChatId}/pdf`}
								target="_blank"
								rel="noreferrer"
								className="inline-flex items-center gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm font-medium hover:bg-muted"
							>
								<ExternalLink className="h-4 w-4" />
								PDF 보기
							</a>
						)}
					</div>
				)}
				{data?.has_render ? (
					<DocumentRender />
				) : (
					<div className="flex-1 flex flex-col items-center justify-center text-muted-foreground gap-4">
						<FileText className="w-12 h-12 opacity-20" />
						<p>아직 문서가 생성되지 않았습니다</p>
					</div>
				)}
			</div>
		</div>
	);
};
