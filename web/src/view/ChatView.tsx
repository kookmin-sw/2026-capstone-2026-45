import { Download, ExternalLink, FileText } from "lucide-react";
import { ChatBox } from "#root/component/ChatBox";
import DocumentRender from "#root/component/DocumentRender";
import { GenerationLogPanel } from "#root/component/GenerationLogPanel";
import { ChatStatus } from "#root/constant";
import { useQueryChatDetail } from "#root/query/chatDetail";
import { useMutationSendMessage } from "#root/query/sendMessage";
import { useAppStore } from "#root/store/useAppStore";

export const ChatView = () => {
	const { activeChatId } = useAppStore();
	const { data, isLoading } = useQueryChatDetail(
		Number(activeChatId),
		activeChatId !== null,
	);
	const sendMessageMutation = useMutationSendMessage(Number(activeChatId));

	const isReady = !isLoading && activeChatId !== null;
	const isAwaitingInput =
		data?.status === ChatStatus.AWAITING_USER_INPUT_COMPANY;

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
				<ChatBox
					onSubmit={(msg) => sendMessageMutation.mutate(msg)}
					onStop={() => {}}
					isStreaming={sendMessageMutation.isPending}
					disabled={!isAwaitingInput || sendMessageMutation.isPending}
					placeholder={
						isAwaitingInput
							? "기업명 또는 종목코드를 입력해주세요"
							: "처리 중입니다..."
					}
				/>
			</div>

			{/* Right Half: Artifact */}
			<div className="w-1/2 flex flex-col bg-muted">
				{data?.is_completed ? (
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
