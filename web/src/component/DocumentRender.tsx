import { ActionIcon, Loader, Tooltip } from "@mantine/core";
import { Download, Printer } from "lucide-react";
import { useEffect, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import { useAppStore } from "#root/store/useAppStore";

import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";

pdfjs.GlobalWorkerOptions.workerSrc = `//unpkg.com/pdfjs-dist@${pdfjs.version}/build/pdf.worker.min.mjs`;

function DocumentRender({
	chatId,
	hideControls = false,
	initialZoom = 1.0,
	autoPrint = false,
}: {
	chatId?: string;
	hideControls?: boolean;
	initialZoom?: number;
	autoPrint?: boolean;
}) {
	const [zoom, setZoom] = useState(initialZoom);
	const [numPages, setNumPages] = useState<number>();
	const { activeChatId } = useAppStore();
	const targetChatId = chatId ?? activeChatId;

	const pdfUrl = targetChatId ? `/api/chats/${targetChatId}/pdf` : null;

	useEffect(() => {
		if (autoPrint && numPages) {
			const timer = setTimeout(() => {
				window.print();
			}, 1000);
			return () => clearTimeout(timer);
		}
	}, [autoPrint, numPages]);

	const handlePrint = () => {
		if (targetChatId) {
			window.open(`/chat/${targetChatId}/print`, "_blank");
		}
	};

	const handleDownload = () => {
		if (targetChatId) {
			window.location.href = `/api/chats/${targetChatId}/hwp`;
		}
	};

	function onDocumentLoadSuccess({ numPages }: { numPages: number }): void {
		setNumPages(numPages);
	}

	return (
		<div className="flex-1 flex flex-col min-h-0">
			{!hideControls && (
				<div className="p-2 border-b border-border bg-background flex items-center gap-2 flex-shrink-0">
					<span className="text-sm font-medium ml-2">줌:&nbsp;</span>
					<ActionIcon
						variant="light"
						color="gray"
						size="sm"
						onClick={() => setZoom((x) => Math.max(x - 0.1, 0.1))}
					>
						-
					</ActionIcon>
					<ActionIcon
						variant="light"
						color="gray"
						size="sm"
						onClick={() => setZoom((x) => x + 0.1)}
					>
						+
					</ActionIcon>
					<span className="text-sm text-muted-foreground">
						&nbsp;{Math.round(zoom * 100)}%
					</span>
					<div className="ml-auto flex items-center gap-2">
						<Tooltip label="HWP 다운로드">
							<ActionIcon
								variant="subtle"
								color="gray"
								size="sm"
								onClick={handleDownload}
								disabled={!targetChatId}
							>
								<Download size={16} />
							</ActionIcon>
						</Tooltip>
						<Tooltip label="인쇄하기">
							<ActionIcon
								variant="subtle"
								color="gray"
								size="sm"
								onClick={handlePrint}
								disabled={!targetChatId}
							>
								<Printer size={16} />
							</ActionIcon>
						</Tooltip>
					</div>
				</div>
			)}
			<div className="printable flex-1 overflow-auto bg-muted p-4 flex flex-col items-center gap-4">
				{pdfUrl ? (
					<Document
						file={pdfUrl}
						onLoadSuccess={onDocumentLoadSuccess}
						loading={<Loader size="xl" />}
						error={
							<div className="p-4 bg-red-50 text-red-600 rounded">
								문서를 불러오는데 실패했습니다. (PDF)
							</div>
						}
					>
						{Array.from(new Array(numPages), (_, index) => (
							<div
								// biome-ignore lint/suspicious/noArrayIndexKey: stable order for PDF pages
								key={`page_${index + 1}`}
								className="shadow-lg bg-white mb-4 last:mb-0"
							>
								<Page
									pageNumber={index + 1}
									scale={zoom}
									loading={<Loader size="md" />}
								/>
							</div>
						))}
					</Document>
				) : (
					<div className="text-muted-foreground p-8">
						표시할 문서가 없습니다.
					</div>
				)}
			</div>
		</div>
	);
}

export default DocumentRender;
