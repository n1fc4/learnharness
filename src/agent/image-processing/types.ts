// Port baseline: @earendil-works/pi-coding-agent 1.1.0 image utilities (MIT).
/** Native resize overrides, supplied by the caller for the selected model. */
export interface ModelImageResizeOptions {
	maxWidth?: number;
	maxHeight?: number;
	maxBytes?: number;
	jpegQuality?: number;
	/** Send the smaller of PNG and JPEG instead of the first fitting encoding.
	 *  Opt-in per provider: a stateless transport that replays every image on
	 *  each request pays for the bytes repeatedly. Dimensions never change
	 *  because of this preference, and an image that already fits is never
	 *  inflated. */
	preferSmallerEncoding?: boolean;
}

export interface ResizedImage {
	data: string;
	mimeType: string;
	originalWidth: number;
	originalHeight: number;
	width: number;
	height: number;
	wasResized: boolean;
}

export interface ProcessImageOptions {
	autoResizeImages?: boolean;
	resizeOptions?: ModelImageResizeOptions;
}

export type ProcessImageResult = {
	ok: true;
	data: string;
	mimeType: string;
	hints: string[];
} | {
	ok: false;
	message: string;
};

export type SupportedImageMimeType = "image/jpeg" | "image/png" | "image/gif" | "image/webp" | "image/bmp";
