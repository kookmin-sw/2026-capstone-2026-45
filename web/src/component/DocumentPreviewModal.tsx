import { Center, Image, Loader, Modal, ScrollArea, Stack } from "@mantine/core";

interface DocumentPreviewModalProps {
	docId: number | null;
	visible: boolean;
	onClose: () => void;
	pagesCnt?: number;
}

export const DocumentPreviewModal = ({
	docId,
	visible,
	onClose,
	pagesCnt = 1,
}: DocumentPreviewModalProps) => {
	const pages = Array.from({ length: pagesCnt }, (_, i) => i);

	return (
		<Modal
			opened={visible}
			onClose={onClose}
			title="문서 미리보기"
			size="xl"
			scrollAreaComponent={ScrollArea}
		>
			{docId ? (
				<Stack gap="md">
					{pages.map((page) => (
						<Image
							key={page}
							src={`/api/documents/${docId}/image/${page}`}
							alt={`Page ${page + 1}`}
						/>
					))}
				</Stack>
			) : (
				<Center h={200}>
					<Loader size="lg" />
				</Center>
			)}
		</Modal>
	);
};
