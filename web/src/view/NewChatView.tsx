import { FileButton, Select } from "@mantine/core";
import { notifications } from "@mantine/notifications";
import { useState } from "react";
import { ChatBox } from "#root/component/ChatBox";
import { DocumentCard } from "#root/component/DocumentCard.tsx";
import { DocumentCardList } from "#root/component/DocumentCardList.tsx";
import { DocumentPreviewModal } from "#root/component/DocumentPreviewModal.tsx";
import { EmptyDocumentList } from "#root/component/EmptyDocumentList.tsx";
import { TEMPLATES } from "#root/constant";
import { useMutateCreateChat } from "#root/query/createChat";
import { useMutateCreateDocument } from "#root/query/createDocument";
import {
	type DocumentListEntry,
	useQueryDocumentList,
} from "#root/query/documentList";
import { useQueryStockList } from "#root/query/stockList";
import { useAppStore } from "#root/store/useAppStore";
import { useNewChatStore } from "#root/store/useNewChatStore";

export const NewChatView = () => {
	const { data } = useQueryDocumentList();
	const { data: stocks } = useQueryStockList();
	const { mutateAsync: createDocument } = useMutateCreateDocument();
	const { mutateAsync: createChat } = useMutateCreateChat();
	const { setActiveChat, setView } = useAppStore();
	const {
		targetDoc,
		sourceDocs,
		stockTicker,
		setTargetDoc,
		setSourceDocs,
		setStockTicker,
		reset,
	} = useNewChatStore();
	const [previewInfo, setPreviewInfo] = useState<{
		id: number;
		pagesCnt: number;
	} | null>(null);

	const isDocValid = targetDoc !== null && stockTicker !== null;

	const handleUpload = async (file: File | null) => {
		if (file) {
			const newDoc = await createDocument(file);
			// Uploaded files are always added to Source Documents
			setSourceDocs((prev) => [...new Set([...prev, newDoc.doc_id])]);
		}
	};

	const docs: DocumentListEntry[] = data?.docs ?? [];

	const handleCreateChat = async (query: string) => {
		if (!isDocValid || !stockTicker) {
			return;
		}

		setView("CHAT");

		try {
			const chatId = await createChat({
				template_id: targetDoc,
				source_docs: sourceDocs,
				query,
				stock_ticker: stockTicker,
			});
			setActiveChat(chatId.toString());
			reset();
		} catch (error) {
			console.error(error);
			notifications.show({
				title: "오류",
				message: "채팅을 생성하는데 실패했습니다",
				color: "red",
			});

			const state = useAppStore.getState();
			if (state.view === "CHAT" && state.activeChatId === null) {
				state.setView("NEW_CHAT");
			}
		}
	};

	const removeSelection = (docId: number, kind: "target" | "source") => {
		if (kind === "target") {
			if (targetDoc === docId) setTargetDoc(null);
		} else {
			setSourceDocs((prev) => prev.filter((id) => id !== docId));
		}
	};

	return (
		<div className="flex-1 flex flex-col overflow-hidden">
			<div className="flex-1 p-8 overflow-y-auto">
				<div className="max-w-5xl mx-auto space-y-12">
					<h1 className="text-3xl font-bold text-foreground">새 채팅 시작</h1>

					{/* Top Section: Template Selection */}
					<section>
						<h2 className="text-xl font-semibold mb-6">템플릿 선택</h2>
						<DocumentCardList>
							{TEMPLATES.map((template) => {
								const isTarget = targetDoc === template.id;

								return (
									<DocumentCard
										key={template.id}
										document={{
											doc_id: template.id,
											display_name: template.name,
											thumbnail: template.thumbnail,
										}}
										onOpen={() =>
											setPreviewInfo({ id: template.id, pagesCnt: 1 })
										}
										selectionState={isTarget ? "target" : undefined}
										buttons={[
											{
												variant: isTarget ? "light" : "filled",
												color: "blue",
												text: isTarget ? "선택 취소" : "템플릿으로 선택",
												action: (id: number) => {
													if (!isTarget) {
														setTargetDoc(id);
													} else {
														setTargetDoc(null);
													}
												},
											},
										]}
									/>
								);
							})}
						</DocumentCardList>
					</section>

					{/* Bottom Section: Source Document Selection */}
					<section>
						<div className="flex items-center justify-between mb-6">
							<h2 className="text-xl font-semibold">참조 문서 선택</h2>
							<FileButton
								onChange={handleUpload}
								accept="application/pdf,text/plain"
							>
								{(props) => (
									<button
										type="button"
										onClick={props.onClick}
										className="text-sm text-primary hover:underline"
									>
										+ 문서 업로드
									</button>
								)}
							</FileButton>
						</div>

						{docs.length === 0 ? (
							<EmptyDocumentList
								onAddFile={() => {
									const btn = document.querySelector(
										'input[type="file"]',
									) as HTMLInputElement;
									btn?.click();
								}}
							/>
						) : (
							<DocumentCardList>
								{docs.map((doc) => {
									const isSource = sourceDocs.includes(doc.doc_id);

									return (
										<DocumentCard
											key={doc.doc_id}
											document={doc}
											onOpen={() =>
												setPreviewInfo({
													id: doc.doc_id,
													pagesCnt: doc.pages_cnt,
												})
											}
											selectionState={isSource ? "source" : undefined}
											buttons={[
												{
													variant: isSource ? "light" : "filled",
													color: "gray",
													text: isSource ? "선택 취소" : "소스 문서로 선택",
													action: (docId: number) => {
														if (!isSource) {
															setSourceDocs((prev) => [
																...new Set([...prev, docId]),
															]);
														} else {
															removeSelection(docId, "source");
														}
													},
												},
											]}
										/>
									);
								})}
							</DocumentCardList>
						)}
					</section>
				</div>
			</div>

			<div className="bg-background border-t border-border">
				<div className="max-w-4xl mx-auto p-4 space-y-4">
					<Select
						label="대상 기업 선택"
						placeholder="기업 이름 또는 티커를 입력하세요"
						data={stocks?.map((s) => ({
							value: s.ticker,
							label: `${s.name} (${s.ticker})`,
						}))}
						searchable
						clearable
						value={stockTicker}
						onChange={setStockTicker}
						nothingFoundMessage="검색 결과가 없습니다"
					/>
					<ChatBox
						onSubmit={handleCreateChat}
						onStop={() => {}}
						isStreaming={false}
						disabled={!isDocValid}
						placeholder={
							!targetDoc
								? "템플릿을 먼저 선택하세요"
								: !stockTicker
									? "대상 기업을 선택하세요"
									: "어떤 내용으로 리포트를 작성할까요?"
						}
					/>
				</div>
			</div>
			<DocumentPreviewModal
				docId={previewInfo?.id ?? null}
				pagesCnt={previewInfo?.pagesCnt}
				visible={previewInfo !== null}
				onClose={() => setPreviewInfo(null)}
			/>
		</div>
	);
};
