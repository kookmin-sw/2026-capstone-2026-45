import { Button, FileButton } from "@mantine/core";
import { Plus } from "lucide-react";
import { useState } from "react";
import { ConfirmDeleteModal } from "#root/component/ConfirmDeleteModal.tsx";
import { DocumentCard } from "#root/component/DocumentCard.tsx";
import { DocumentCardList } from "#root/component/DocumentCardList.tsx";
import { DocumentPreviewModal } from "#root/component/DocumentPreviewModal.tsx";
import { EmptyDocumentList } from "#root/component/EmptyDocumentList.tsx";
import { RenameDocumentModal } from "#root/component/RenameDocumentModal.tsx";
import { useMutateCreateDocument } from "#root/query/createDocument";
import { useMutationDeleteDocument } from "#root/query/deleteDocument";
import {
	type DocumentListEntry,
	useQueryDocumentList,
} from "#root/query/documentList";

export const LibraryView = () => {
	const { data } = useQueryDocumentList();
	const { mutate } = useMutateCreateDocument();
	const { mutate: deleteDocument } = useMutationDeleteDocument();
	const [renameModalDoc, setRenameModalDoc] = useState<{
		docId: number;
		displayName: string;
	} | null>(null);
	const [deleteModalDoc, setDeleteModalDoc] = useState<{
		docId: number;
		displayName: string;
	} | null>(null);
	const [previewInfo, setPreviewInfo] = useState<{
		id: number;
		pagesCnt: number;
	} | null>(null);

	const docs: DocumentListEntry[] = data?.docs ?? [];

	const onRename = (docId: number) => {
		const doc = docs.find((d) => d.doc_id === docId);
		if (doc) {
			setRenameModalDoc({ docId, displayName: doc.display_name });
		}
	};

	const onDelete = (docId: number) => {
		const doc = docs.find((d) => d.doc_id === docId);
		if (doc) {
			setDeleteModalDoc({ docId, displayName: doc.display_name });
		}
	};

	const handleConfirmDelete = () => {
		if (deleteModalDoc) {
			deleteDocument(deleteModalDoc.docId);
			setDeleteModalDoc(null);
		}
	};

	const handleUpload = (file: File | null) => {
		if (file) {
			mutate(file);
		}
	};

	if (docs.length === 0) {
		return (
			<div className="flex-1 p-8">
				<FileButton onChange={handleUpload} accept="application/pdf,text/plain">
					{(props) => <EmptyDocumentList onAddFile={props.onClick} />}
				</FileButton>
			</div>
		);
	}

	return (
		<div className="flex-1 p-8 overflow-y-auto">
			<div className="max-w-5xl mx-auto">
				<div className="flex justify-between items-center mb-8">
					<h1 className="text-3xl font-bold text-foreground">
						문서 라이브러리
					</h1>
					<FileButton
						onChange={handleUpload}
						accept="application/pdf,text/plain"
					>
						{(props) => (
							<Button
								{...props}
								leftSection={<Plus size={18} />}
								variant="filled"
								color="blue"
							>
								파일 업로드
							</Button>
						)}
					</FileButton>
				</div>
				<DocumentCardList>
					{docs.map((doc) => {
						return (
							<DocumentCard
								key={doc.doc_id}
								document={doc}
								onOpen={() =>
									setPreviewInfo({ id: doc.doc_id, pagesCnt: doc.pages_cnt })
								}
								buttons={[
									{
										variant: "light",
										color: "blue",
										text: "이름 바꾸기",
										action: onRename,
									},
									{
										variant: "filled",
										color: "red",
										text: "삭제",
										action: onDelete,
									},
								]}
							/>
						);
					})}
				</DocumentCardList>
			</div>
			{renameModalDoc && (
				<RenameDocumentModal
					docId={renameModalDoc.docId}
					currentName={renameModalDoc.displayName}
					visible={true}
					onClose={() => setRenameModalDoc(null)}
				/>
			)}
			{deleteModalDoc && (
				<ConfirmDeleteModal
					visible={true}
					title="문서 삭제"
					message={`"${deleteModalDoc.displayName}"을(를) 삭제하시겠습니까?`}
					onCancel={() => setDeleteModalDoc(null)}
					onConfirm={handleConfirmDelete}
				/>
			)}
			<DocumentPreviewModal
				docId={previewInfo?.id ?? null}
				pagesCnt={previewInfo?.pagesCnt}
				visible={previewInfo !== null}
				onClose={() => setPreviewInfo(null)}
			/>
		</div>
	);
};
